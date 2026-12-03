"""Compare local layer-wise or free-running m350 against Radiance taps."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from loop_trainer.cli import _base_identity, _execution, _load_backend
from loop_trainer.config import LoopConfig
from loop_trainer.hy4_rad import _build_backend, _config, _load_layer, open_hy4_rad_weights
from loop_trainer.rad import RadFile
from loop_trainer.rad_weights import RadExperts


_MAX_ROWS = 256
_ORIENTATION_LAYER = 11
_ENGRAM_LAYERS = {1, 11, 21, 31}
_STEP = re.compile(r"step (\d+) prefill n_seq=1 n_tok=(\d+)\s+\[0\] slot=\d+ q=(\d+) ctx=(\d+)")
# Limits (engine: stock Radiance v2.4.1 + keptn r3.2). Neither publishes a layer-level Hy4 parity
# figure, so each limit is max(2 x the engine's own floor, a provisional limit from keptn's docs).
# The floor is the same metric between the served capture (exl3i EXL3I_MOE_MODE=auto, which runs
# long routed launches with int8 activations) and an EXL3I_MOE_MODE=f16 capture of the same prompt
# (`compare --floor DIR`). It is also the int8-activation effect that plan M3.6 asks for.
# Provisional tap limit: keptn's exl3i README "Numerics" bounds the device against its host
# reference at one bf16 ulp of the largest output, max|ref| / 128.
_PROVISIONAL_TAP = 2.0 ** -7
# keptn's m350 model card: KL mean 0.01278 and top-1 96.67% against HF bf16 (TP2, bf16 KV). The
# trainer must reproduce the served m350 well inside its own quantisation error: a tenth of it.
_M350_KL = 0.01278
_PROVISIONAL_KL = 0.1 * _M350_KL
_PROVISIONAL_TOP1 = 0.98      # at most 2% of rows flip; near ties at ~255 rows
_PROVISIONAL_ROUTE_MISS = 0.03
_DEFAULT_PROMPT = """A city library wants to lend portable sensors. Draft a short note for a patron
who has never configured one, and include a reminder about privacy and returning the device.
For a practice log, a thermometer records 18, 21, 19 and 22 degrees. Calculate the mean, then
explain how a sensor which consistently reads two degrees high changes the answer. A technician
writes `for reading in samples: total = reading` and divides by the number of samples. Identify
the mistake, suggest a test case, and give a corrected Python loop. Finally, write a polite reply
to a patron who wants to borrow the kit on Friday even though the library closes early that day.
A good response should distinguish what can be decided now from what needs the librarian's help."""


def prepare(cfg, out, prompt, long):
    with RadFile(cfg["rad_path"]) as rad:
        model = _config(rad)
    indexed = [i for i, kind in enumerate(model.layer_types) if kind == "indexed_attention"]
    sliding = [i for i, kind in enumerate(model.layer_types) if kind == "sliding_attention"]
    selected = {0, 41, *_ENGRAM_LAYERS}
    selected |= {next(i for i in indexed if i not in selected), next(i for i in sliding if i not in selected)}
    swa = next(i for i in sliding if i not in _ENGRAM_LAYERS)
    max_rows = 1024 if long else _MAX_ROWS
    layers = [swa] if long else list(range(model.num_hidden_layers))
    moe = [i for i in layers if model.mlp_layer_types[i] == "sparse"]
    detail = [swa] if long else sorted(selected)
    residuals = set(layers) | {i - 1 for i in layers if i > 0}
    taps = [f"dbg.resid.{i}" for i in sorted(residuals)]
    taps += [f"dbg.stream_in.{i}" for i in detail if i in _ENGRAM_LAYERS]
    taps += [f"dbg.{key}.{i}" for i in moe for key in ("router_logits", "router_topk_idx", "router_topk_w")]
    taps += [f"dbg.index_nsel.{i}" for i in indexed]
    taps += [f"dbg.{key}.{i}" for i in detail for key in ("resid_mid", "ffn_in_norm", "mlp_out")]
    if not long:
        taps += [f"dbg.moe_routed_in.{_ORIENTATION_LAYER}", "dbg.embed", "dbg.final_hidden"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus.jsonl").write_text(json.dumps({"prompt": prompt, "source": "m350-parity"}) + "\n")
    (out / "tap-list.txt").write_text(",".join(f"{name}:{max_rows}" for name in taps) + "\n")
    (out / "max-rows.txt").write_text(f"{max_rows}\n")
    (out / "plan.json").write_text(json.dumps({
        "layers": layers, "detail_layers": detail, "indexed_layers": indexed, "routed_layers": moe,
        "max_rows": max_rows, "long": long, "swa": swa, "window": model.sliding_window,
    }, indent=2) + "\n")


class Capture:
    def __init__(self, out, device, max_rows=_MAX_ROWS):
        self.out, self.device = out, device
        root = out / "kld"
        meta = json.loads((root / "kld.json").read_text())
        self.rows = meta["rows"]
        self.vocab = meta["n_vocab"]
        self.ids = np.fromfile(root / "tokens.i32", dtype="<i4")
        if (len(meta["docs"]) != 1 or meta["format"] != "radiance-kld-1" or not 2 <= len(self.ids) <= max_rows
                or meta["docs"][0]["tokens"] != len(self.ids) or self.rows != len(self.ids) - 1):
            raise ValueError("Expected one complete dense KLD capture within the prepared token limit")
        self.reference = np.memmap(root / "logp.f16", mode="r", dtype="<f2", shape=(self.rows, self.vocab))
        top_entry = np.dtype([("id", "<i4"), ("logp", "<f4")])
        self.top = np.memmap(root / "top.bin", mode="r", dtype=top_entry, shape=(self.rows, meta["top"]))
        matches = [(int(step), int(n)) for step, n, q, ctx in _STEP.findall((out / "engine.log").read_text())
                   if int(ctx) == 0 and int(q) == int(n) and int(n) in {self.rows, len(self.ids)}]
        if len(matches) != 1:
            raise ValueError(f"Expected one unchunked prefill, got {matches}")
        self.step, self.active_rows = matches[0]

    def tap(self, name, width, dtype=torch.bfloat16):
        matches = list((self.out / "taps").glob(f"{self.step}--*dbg.{name}.bin"))
        if len(matches) != 1:
            raise ValueError(f"Expected one rank-0 tap {name} for step {self.step}, got {matches}")
        types = {torch.int32: "<i4", torch.float32: "<f4", torch.bfloat16: "<i2"}
        host = torch.from_numpy(np.fromfile(matches[0], dtype=types[dtype])).view(dtype)
        if host.numel() % width or host.numel() < self.active_rows * width:
            raise ValueError(f"Tap {name} is truncated or has the wrong width")
        return host.view(-1, width)[:self.active_rows].to(self.device)


def _router_metrics(actual, logits, ids, weights):
    trainer_logits, trainer_weights, choices = actual
    match = choices[..., None] == ids[:, None, :]
    expected = (match * weights[:, None, :]).sum(-1)
    active = match.any(-1)
    return {
        "logits_rel_l2": _error(trainer_logits, logits),
        "topk_overlap": float(active.float().mean()),
        "exact_rows": float(active.all(-1).float().mean()),
        "matched_weights_rel_l2": _error(trainer_weights[active], expected[active]) if active.any() else 1.0,
    }


def _router_limits(floor, tap_limit):
    """Router limits: twice the engine's own auto-vs-f16 router distance, or the provisional."""
    miss = max(2 * (1 - floor["topk_overlap"]), _PROVISIONAL_ROUTE_MISS) if floor else _PROVISIONAL_ROUTE_MISS
    return {
        "logits_rel_l2": max(2 * floor["logits_rel_l2"], tap_limit) if floor else tap_limit,
        "topk_overlap": 1 - miss,
        "matched_weights_rel_l2": (max(2 * floor["matched_weights_rel_l2"], tap_limit) if floor
                                   else tap_limit),
    }


def _router_pass(metrics, limits):
    return (metrics["logits_rel_l2"] <= limits["logits_rel_l2"]
            and metrics["topk_overlap"] >= limits["topk_overlap"]
            and metrics["matched_weights_rel_l2"] <= limits["matched_weights_rel_l2"])


class Floor:
    """The engine's own distance for each compared quantity (served capture vs the f16 capture)."""

    def __init__(self, cap, other):
        self.cap, self.other, self.values = cap, other, {}
        if other is None:
            return
        if (not np.array_equal(cap.ids, other.ids) or cap.active_rows != other.active_rows
                or cap.vocab != other.vocab):
            raise ValueError("The floor capture must prefill the same tokens as the capture")
        modes = [(c.out / "moe-mode.txt").read_text().strip() for c in (cap, other)]
        if modes != ["auto", "f16"]:
            raise ValueError(f"Expected an auto capture and an f16 floor capture, got {modes}")

    def rel(self, key, name, width, dtype=torch.bfloat16, source=None, rows=slice(None)):
        """Engine floor of `_error` on tap `name`, or of the update from `source(capture)`, each
        capture measured from its own input so the f16 run's upstream drift is not counted."""
        if self.other is None:
            return 0.0
        served = self.cap.tap(name, width, dtype)[rows].float()
        f16 = self.other.tap(name, width, dtype)[rows].float()
        if source is None:
            value = _error(f16, served)
        else:
            value = _error(f16 - source(self.other)[rows].float(), served - source(self.cap)[rows].float())
        self.values[key] = value
        return value

    def router(self, key, num_experts, top_k):
        if self.other is None:
            return None
        i = key.rsplit(".", 1)[1]
        actual = (self.other.tap(f"router_logits.{i}", num_experts, torch.float32),
                  self.other.tap(f"router_topk_w.{i}", top_k, torch.float32),
                  self.other.tap(f"router_topk_idx.{i}", top_k, torch.int32).long())
        value = _router_metrics(actual, self.cap.tap(f"router_logits.{i}", num_experts, torch.float32),
                                self.cap.tap(f"router_topk_idx.{i}", top_k, torch.int32).long(),
                                self.cap.tap(f"router_topk_w.{i}", top_k, torch.float32))
        self.values[key] = value
        return value

    def head(self):
        """KL(served || f16) and top-1 agreement between the two engine KLD records."""
        if self.other is None:
            return None
        kl_sum = 0.0
        for start in range(0, self.cap.rows, 32):
            stop = min(start + 32, self.cap.rows)
            p = F.log_softmax(torch.from_numpy(self.cap.reference[start:stop].astype(np.float32)), dim=-1)
            q = F.log_softmax(torch.from_numpy(self.other.reference[start:stop].astype(np.float32)), dim=-1)
            kl_sum += float(F.kl_div(q, p, reduction="sum", log_target=True))
        top1 = float((self.cap.top["id"][:, 0] == self.other.top["id"][:, 0]).mean())
        self.values["head"] = {"mean_kl": kl_sum / self.cap.rows, "top1": top1}
        return self.values["head"]


def _error(actual, expected):
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    if not a.isfinite().all() or not b.isfinite().all() or a.shape != b.shape:
        raise ValueError("Invalid tap or trainer output")
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _check_orientation(capture, moe, ids, weights, hidden_size):
    # Anchor this probe in Radiance's inputs to isolate the routed matrix orientation and
    # gate/up order from accumulated hidden or router drift. The TP2 tap is post all-reduce.
    layer = _ORIENTATION_LAYER
    bank = moe.experts
    tr = capture.tap(f"moe_routed_in.{layer}", bank.down[0].shape[-1])
    ffn = capture.tap(f"ffn_in_norm.{layer}", hidden_size)
    expected = capture.tap(f"mlp_out.{layer}", hidden_size)
    base, transposed, swapped, wrong = (torch.zeros_like(tr) for _ in range(4))
    with bank.scratch() as scratch:
        for expert_id in ids.unique().tolist():
            if expert_id == len(bank.down):
                continue
            tokens, slots = torch.where(ids == expert_id)
            bank.decode_pair(expert_id, scratch)
            gate_up, down = scratch
            gate, up = F.linear(tr[tokens], gate_up).chunk(2, dim=-1)
            active = F.silu(gate.clamp(max=bank.limit)) * up.clamp(-bank.limit, bank.limit)
            flipped = F.silu(up.clamp(max=bank.limit)) * gate.clamp(-bank.limit, bank.limit)
            scale = weights[tokens, slots, None]
            for dest, result in ((base, F.linear(active, down)), (transposed, F.linear(active, down.T)),
                                 (swapped, F.linear(flipped, down))):
                dest.index_add_(0, tokens, (result * scale).to(dest.dtype))
            bad = bank.project(tr[tokens], (expert_id + 1) % len(bank.down), scratch)
            wrong.index_add_(0, tokens, (bad * scale).to(wrong.dtype))
    shared = moe.shared_experts(ffn)
    errors = [_error(moe.combine_output_norm(moe.post_expert_proj(x) + shared), expected)
              for x in (base, transposed, swapped, wrong)]
    return dict(zip(("stored", "transposed_down", "swapped_gate_up", "wrong_expert"), errors))


def _update_error(actual, expected, source):
    return _error(actual.float() - source.float(), expected.float() - source.float())


def _update_limit(actual, source, tap_limit):
    # Allow twice the BF16 floor. Estimate the additive floor for a subtraction
    # from the two BF16 endpoint ULPs, while keeping independent sub-block taps at host scale.
    a, b = actual.float(), source.float()
    floor = float((a.abs() + b.abs()).norm() / (a - b).norm().clamp_min(1e-12)) / 256
    return max(tap_limit, 2 * floor)


def _proposed_limit(tap_limit, engine_floor, trainer_floor):
    """Proposed per-layer limit for a chained per-layer tap (resid, ffn_in, mlp_out): twice the larger
    of the engine's int8-vs-f16 floor and the trainer's own BF16-vs-f32 floor, never below the
    provisional tap limit. Off unless `--proposed-limits` (see out/parity-review/DIAG.md "Fix")."""
    return max(tap_limit, 2 * engine_floor, 2 * trainer_floor)


@contextmanager
def _float32(layer, dtype):
    """Run one decoder layer in f32 on the same weights: half-precision parameters and buffers are
    upcast in place and restored exactly afterwards. Routed experts (Triton, BF16-only) still run
    in `dtype` on an input cast down; Engram tables stay as stored (their rows are exact in f32)."""
    saved = []
    for module in layer.modules():
        if isinstance(module, torch.nn.Embedding) or type(module).__name__ == "HYV4FlashEngramEmbedding":
            continue
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is not None and tensor.dtype in (torch.bfloat16, torch.float16):
                saved.append((tensor, tensor.data))
                tensor.data = tensor.data.float()
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    patched = isinstance(experts, RadExperts)
    if patched:
        own_forward = experts.__dict__.get("forward")
        forward = experts.forward
        experts.forward = lambda x, indices, weights: forward(x.to(dtype), indices, weights).float()
    try:
        yield
    finally:
        for tensor, data in saved:
            tensor.data = data
        if patched:
            if own_forward is None:
                del experts.forward
            else:
                experts.forward = own_forward


def _context_float32(ctx):
    return type(ctx)({k: m.float() for k, m in ctx.masks.items()}, ctx.rotary, ctx.engram_mask, ctx.lookups)


def _isolated_mlp(layer, ffn_in):
    """The trainer's MLP and post-MLP norm on the engine's own `ffn_in_norm` tap."""
    return layer.post_mlp_layernorm(layer.mlp(ffn_in))


def _run_layer(backend, i, incoming, ctx, detail, routed):
    """Run layer i, returning its output and the router / mid-stream / ffn_in / mlp_out values."""
    layer = backend.layers[i]
    saved = {}

    def capture(name):
        def hook(_module, _inputs, output):
            saved[name] = output
        return hook

    handles = []
    if routed:
        handles.append(layer.mlp.gate.register_forward_hook(capture("router")))
    if detail:
        handles.extend((
            layer.ffn_hc.register_forward_pre_hook(lambda _m, args: saved.update(mid=args[0])),
            layer.post_attention_layernorm.register_forward_hook(capture("ffn_in")),
            layer.post_mlp_layernorm.register_forward_hook(capture("mlp_out")),
        ))
    try:
        hidden = backend.run_layer(i, incoming, ctx, 0)
    finally:
        for handle in handles:
            handle.remove()
    return hidden, saved


def _head(cap, backend, hidden):
    kl_sum, top1 = 0.0, 0
    for start in range(0, cap.rows, 32):
        stop = min(start + 32, cap.rows)
        ref = torch.from_numpy(cap.reference[start:stop].astype(np.float32)).to(cap.device)
        p = F.log_softmax(ref, dim=-1)
        q = F.log_softmax(backend.head(hidden[:, start:stop])[0].float(), dim=-1)
        kl_sum += float(F.kl_div(q, p, reduction="sum", log_target=True))
        top = torch.from_numpy(cap.top["id"][start:stop, 0].copy()).to(cap.device)
        top1 += int((top == q.argmax(-1)).sum())
    return {"mean_kl": kl_sum / cap.rows, "top1": top1 / cap.rows}


@torch.inference_mode()
def compare(cfg, out, tap_limit, kl_limit, top1_limit, layerwise, floor_dir=None, *, chained=False,
            only_layers=None, isolate_mlp=False, trainer_floor=False, proposed_limits=False, report_path=None):
    """`layerwise` feeds each layer the engine's input; `chained` uses the same per-layer loader but
    feeds each layer the trainer's own output (drift from the embedding). `only_layers` limits the run
    (no head check). `isolate_mlp` adds the MLP on the engine's `ffn_in` (diagnostic, 2^-7, not part
    of the gate); `trainer_floor` reruns each layer in f32 for the trainer's own BF16-vs-f32 floor;
    `proposed_limits` (off by default) gates resid/ffn_in/mlp_out with `_proposed_limit`."""
    if chained and layerwise:
        raise ValueError("--chained and --layerwise are exclusive")
    if (trainer_floor or proposed_limits or isolate_mlp) and not layerwise:
        raise ValueError("--isolate-mlp, --trainer-floor and --proposed-limits need --layerwise")
    if proposed_limits and not trainer_floor:
        raise ValueError("--proposed-limits needs --trainer-floor")
    if only_layers and chained:
        raise ValueError("A chained run starts at the embedding and runs every layer")
    plan = json.loads((out / "plan.json").read_text())
    device, dtype = _execution(cfg)
    cuda = device.type == "cuda"
    cap = Capture(out, device, plan["max_rows"])
    floor = Floor(cap, Capture(floor_dir, device, plan["max_rows"]) if floor_dir else None)
    if floor_dir and json.loads((floor_dir / "plan.json").read_text()) != plan:
        raise ValueError("The floor capture was prepared with a different plan")

    def tap_lim(engine_floor):
        return max(2 * engine_floor, tap_limit)

    def layer_input(c, i):
        return c.tap(f"resid.{i - 1}", width) if i else c.tap("embed", size).repeat(1, backend.hc_mult)
    if plan["long"] and (not layerwise or cap.active_rows <= plan["window"]):
        raise ValueError("The sliding-window capture requires layer-wise execution and over 512 tokens")
    for i in plan["indexed_layers"]:
        if torch.count_nonzero(cap.tap(f"index_nsel.{i}", 1, torch.int32)):
            raise ValueError(f"Radiance selected sparse groups at layer {i}")
    loop = LoopConfig(**cfg["loop"])
    provider = staging = None
    max_bank = 0
    if layerwise or chained:
        identity = _base_identity(cfg)
        provider = open_hy4_rad_weights(Path(cfg["rad_path"]), device=device, dtype=dtype,
                                        expected_sha256=identity["sha256"], revision=identity["revision"],
                                        expert_decode="triton" if cuda else "cpu")
        backend = _build_backend(provider, loop.core_start, "parity")
        # A CPU run (desk check of dense layer 0) decodes on the host and stages nothing.
        staging = provider._device_experts
        if staging is not None and staging.registered_bytes:
            raise RuntimeError("The parity backend registered expert banks before the layer loop")
    else:
        backend = _load_backend(cfg, loop, "online")
    size, width = backend.hidden_size, backend.hidden_size * backend.hc_mult
    if len(cap.ids) > backend.config.index_topk or cap.vocab != backend.vocab_size:
        raise ValueError("Capture exceeds the dense index limit or uses a different vocabulary")
    ids = torch.tensor(cap.ids[:cap.active_rows], dtype=torch.long, device=device)[None, :]
    hidden, ctx = backend.embed(ids, None)
    failures, layers, controls, isolation = [], {}, {}, []
    isolated_failures, table = [], []
    head = None
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    run_layers = plan["layers"]
    if only_layers is not None:
        missing = sorted(set(only_layers) - set(run_layers))
        if missing:
            raise ValueError(f"Layers {missing} are not in the prepared plan")
        run_layers = [i for i in run_layers if i in only_layers]
    ctx32 = _context_float32(ctx) if trainer_floor else None

    for i in run_layers:
        layer = backend.layers[i]
        if provider is not None:
            if staging is not None and (staging.staged_bytes or staging.registered_bytes):
                raise RuntimeError(f"Expert banks still staged before layer {i}: {staging.staged_bytes} bytes")
            _load_layer(provider, layer, f"blk.{i}.")
            layer_bank_bytes = staging.registered_bytes if staging is not None else 0
            max_bank = max(max_bank, layer_bank_bytes)
        source = (cap.tap(f"resid.{i - 1}", width) if i else cap.tap("embed", size).repeat(1, backend.hc_mult))[None]
        if layerwise:
            hidden = source
        result = {}
        layers[i] = result
        detail = i in plan["detail_layers"]
        routed = i in plan["routed_layers"]
        incoming = hidden
        hidden, saved = _run_layer(backend, i, incoming, ctx, detail, routed)
        own = {}
        if trainer_floor:
            # Same engine input, same weights, f32 arithmetic: the trainer's own precision floor.
            with _float32(layer, dtype):
                hidden32, saved32 = _run_layer(backend, i, incoming.float(), ctx32, detail, False)
            result["f32"] = {"residual_rel_l2": _error(hidden32, cap.tap(f"resid.{i}", width)[None])}
            own["resid"] = _error(hidden, hidden32)
            if detail:
                own["ffn_in"] = _error(saved["ffn_in"], saved32["ffn_in"])
                own["mlp_out"] = _error(saved["mlp_out"], saved32["mlp_out"])
                result["f32"]["ffn_in"] = _error(saved32["ffn_in"], cap.tap(f"ffn_in_norm.{i}", size))
                result["f32"]["mlp_out"] = _error(saved32["mlp_out"], cap.tap(f"mlp_out.{i}", size))
            del hidden32, saved32
        if detail and isolate_mlp:
            engine_in = cap.tap(f"ffn_in_norm.{i}", size)[None]
            engine_out = cap.tap(f"mlp_out.{i}", size)
            iso = _isolated_mlp(layer, engine_in)
            result["isolated_mlp_out"] = _error(iso, engine_out)
            result["isolated_mlp_limit"] = tap_limit
            if trainer_floor:
                with _float32(layer, dtype):
                    iso32 = _isolated_mlp(layer, engine_in.float())
                result["f32"]["isolated_mlp_out"] = _error(iso32, engine_out)
                own["isolated_mlp_out"] = _error(iso, iso32)
            if result["isolated_mlp_out"] > tap_limit:
                isolated_failures.append(f"layer {i} isolated MLP")
        if own:
            result["trainer_floor"] = own

        def chained_limit(key, engine_floor):
            if proposed_limits:
                return _proposed_limit(tap_limit, engine_floor, own[key])
            return tap_lim(engine_floor)

        target = cap.tap(f"resid.{i}", width)[None]
        residual_limit = chained_limit("resid", floor.rel(f"resid.{i}", f"resid.{i}", width))
        limit = max(2 * floor.rel(f"update.{i}", f"resid.{i}", width, source=lambda c: layer_input(c, i)),
                    _update_limit(target, source, tap_limit))
        result.update(residual_rel_l2=_error(hidden, target), residual_limit=residual_limit,
                      update_rel_l2=_update_error(hidden, target, source), update_limit=limit)
        if result["residual_rel_l2"] > residual_limit or (layerwise and result["update_rel_l2"] > limit):
            failures.append(f"layer {i} residual/update")
        passed_router = True
        if routed:
            gate = layer.mlp.gate
            ref_logits = cap.tap(f"router_logits.{i}", gate.num_experts, torch.float32)
            ref_ids = cap.tap(f"router_topk_idx.{i}", gate.top_k, torch.int32).long()
            ref_weights = cap.tap(f"router_topk_w.{i}", gate.top_k, torch.float32)
            result["router"] = _router_metrics(saved["router"], ref_logits, ref_ids, ref_weights)
            router_limits = _router_limits(floor.router(f"router.{i}", gate.num_experts, gate.top_k), tap_limit)
            result["router_limits"] = router_limits
            passed_router = _router_pass(result["router"], router_limits)
            if not passed_router:
                failures.append(f"layer {i} router")
        if detail:
            target_mid = cap.tap(f"resid_mid.{i}", width)[None]
            mid = saved["mid"].flatten(-2)
            stream = source
            if i in _ENGRAM_LAYERS:
                stream = cap.tap(f"stream_in.{i}", width)[None]
                actual_stream = backend._apply_engram(i, incoming.unflatten(-1, (backend.hc_mult, size)), ctx)
                result["engram_update"] = _update_error(actual_stream.flatten(-2), stream, source)
                engram_limit = max(2 * floor.rel(f"engram_update.{i}", f"stream_in.{i}", width,
                                                 source=lambda c: layer_input(c, i)),
                                   _update_limit(stream, source, tap_limit))
                if layerwise and result["engram_update"] > engram_limit:
                    failures.append(f"layer {i} Engram update")
            result["attention_update"] = _update_error(mid, target_mid, stream)
            result["ffn_update"] = _update_error(hidden, target, target_mid)
            result["ffn_in"] = _error(saved["ffn_in"], cap.tap(f"ffn_in_norm.{i}", size))
            result["mlp_out"] = _error(saved["mlp_out"], cap.tap(f"mlp_out.{i}", size))
            stream_name = f"stream_in.{i}" if i in _ENGRAM_LAYERS else None
            attention_limit = max(2 * floor.rel(
                f"attention_update.{i}", f"resid_mid.{i}", width,
                source=lambda c: c.tap(stream_name, width) if stream_name else layer_input(c, i)),
                                  _update_limit(target_mid, stream, tap_limit))
            ffn_limit = max(2 * floor.rel(f"ffn_update.{i}", f"resid.{i}", width,
                                          source=lambda c: c.tap(f"resid_mid.{i}", width)),
                            _update_limit(target, target_mid, tap_limit))
            ffn_in_limit = chained_limit("ffn_in", floor.rel(f"ffn_in.{i}", f"ffn_in_norm.{i}", size))
            mlp_out_limit = chained_limit("mlp_out", floor.rel(f"mlp_out.{i}", f"mlp_out.{i}", size))
            result["detail_limits"] = {"attention_update": attention_limit, "ffn_update": ffn_limit,
                                       "ffn_in": ffn_in_limit, "mlp_out": mlp_out_limit}
            if layerwise and (result["attention_update"] > attention_limit or result["ffn_update"] > ffn_limit):
                failures.append(f"layer {i} attention/FFN update")
            if result["ffn_in"] > ffn_in_limit or result["mlp_out"] > mlp_out_limit:
                failures.append(f"layer {i} FFN tap")

        if isolate_mlp or trainer_floor:
            row = {"layer": i, "mlp": "sparse" if routed else "dense",
                   "residual": result["residual_rel_l2"], "residual_limit": residual_limit,
                   "residual_engine_floor": floor.values.get(f"resid.{i}", 0.0)}
            if detail:
                for key in ("ffn_in", "mlp_out"):
                    row[key] = result[key]
                    row[f"{key}_limit"] = result["detail_limits"][key]
                    row[f"{key}_engine_floor"] = floor.values.get(f"{key}.{i}", 0.0)
                row["isolated_mlp_out"] = result.get("isolated_mlp_out")
            if trainer_floor:
                row["f32"] = result["f32"]
                row["trainer_floor"] = own
                names = {"residual": "resid", "ffn_in": "ffn_in", "mlp_out": "mlp_out"}
                row["proposed"] = {key: _proposed_limit(tap_limit, row[f"{key}_engine_floor"], own[name])
                                   for key, name in names.items() if f"{key}_engine_floor" in row}
            table.append(row)

        if i == _ORIENTATION_LAYER and passed_router:
            isolation.append({"layer": i, "reason": "isolated down/gate-up controls after free router passed"})
            orientation = _check_orientation(cap, layer.mlp, ref_ids, ref_weights, size)
            result["isolated_orientation"] = orientation
            if orientation["stored"] > mlp_out_limit:
                failures.append("stored expert orientation")
            for name in ("transposed_down", "swapped_gate_up", "wrong_expert"):
                controls[name] = orientation[name] > mlp_out_limit
            logits, weights, indices = saved["router"]
            wrong_route = (logits, weights, (indices + 1) % layer.mlp.gate.num_experts)
            controls["wrong_expert"] &= not _router_pass(
                _router_metrics(wrong_route, ref_logits, ref_ids, ref_weights), router_limits,
            )
            norm = layer.post_attention_layernorm
            saved_weight = norm.weight
            perturbed = saved_weight.clone()
            perturbed[::2] *= 1.5
            def norm_control(_m, args, _value):
                return F.rms_norm(args[0].float(), norm.weight.shape, perturbed.float(), norm.variance_epsilon)
            # Use the same unforced layer input; perturb only the norm's output.
            probe = {}
            def record_norm(module, args, output):
                probe["value"] = norm_control(module, args, output)
            handle = norm.register_forward_hook(record_norm)
            try:
                backend.run_layer(i, incoming, ctx, 0)
            finally:
                handle.remove()
            controls["perturbed_norm"] = _error(probe["value"], cap.tap(f"ffn_in_norm.{i}", size)) > ffn_in_limit

        if plan["long"]:
            dense_ctx = type(ctx)({**ctx.masks, layer.attention_type: ctx.masks["indexed_attention"]},
                                  ctx.rotary, ctx.engram_mask, ctx.lookups)
            probe = {}
            h = layer.ffn_hc.register_forward_pre_hook(lambda _m, args: probe.update(mid=args[0]))
            try:
                backend.run_layer(i, incoming, dense_ctx, 0)
            finally:
                h.remove()
            tail = slice(plan["window"], None)
            ref_mid = cap.tap(f"resid_mid.{i}", width)[None]
            result["swa_tail_attention_update"] = _update_error(mid[:, tail], ref_mid[:, tail], source[:, tail])
            result["dense_control_attention_update"] = _update_error(
                probe["mid"].flatten(-2)[:, tail], ref_mid[:, tail], source[:, tail])
            tail_limit = max(2 * floor.rel(f"swa_tail_update.{i}", f"resid_mid.{i}", width,
                                           source=lambda c: layer_input(c, i), rows=tail),
                             _update_limit(ref_mid[:, tail], source[:, tail], tap_limit))
            result["swa_tail_limit"] = tail_limit
            if result["swa_tail_attention_update"] > tail_limit:
                failures.append("sliding-window attention tail")
            controls["disabled_sliding_window"] = result["dense_control_attention_update"] > tail_limit

        if provider is not None:
            if cuda:
                torch.cuda.synchronize(device)
            result["staged_expert_bytes"] = layer_bank_bytes
            if staging is not None and staging.peak_staged_bytes > max_bank:
                raise RuntimeError(f"Layer {i} staged {staging.peak_staged_bytes} bytes, over one layer's banks")
            experts = getattr(layer.mlp, "experts", None)
            if hasattr(experts, "release"):
                experts.release()
            if staging is not None and (staging.staged_bytes or staging.registered_bytes):
                raise RuntimeError(f"Layer {i} left {staging.staged_bytes} expert bytes staged")
            backend.layers[i] = torch.nn.Identity()
            del layer
            # Layer layouts vary in packed size. Return unused allocator slabs before staging
            # the next bank, while keeping the shared decoded scratch resident.
            if cuda:
                torch.cuda.empty_cache()
    if not plan["long"] and only_layers is None:
        head = _head(cap, backend, hidden)
        head["final_hidden_rel_l2"] = _error(backend.final_hidden(hidden), cap.tap("final_hidden", size))
        head_floor = floor.head()
        if head_floor:
            kl_limit = max(2 * head_floor["mean_kl"], kl_limit)
            top1_limit = min(top1_limit, 1 - 2 * (1 - head_floor["top1"]))
        final_limit = tap_lim(floor.rel("final_hidden", "final_hidden", size))
        head["limits"] = {"mean_kl": kl_limit, "top1": top1_limit, "final_hidden_rel_l2": final_limit}
        if head["mean_kl"] > kl_limit or head["top1"] < top1_limit or head["final_hidden_rel_l2"] > final_limit:
            failures.append("head")
    expected_controls = ({"disabled_sliding_window"} if plan["long"]
                         else {"transposed_down", "swapped_gate_up", "wrong_expert", "perturbed_norm"})
    if (plan["swa"] if plan["long"] else _ORIENTATION_LAYER) not in run_layers:
        expected_controls = set()  # a --layers run without the control layer
    failures.extend(f"negative control {name}" for name in sorted(expected_controls) if not controls.get(name))
    report = {
        "pass": not failures, "failures": failures, "layerwise": layerwise, "chained": chained,
        "run_layers": run_layers, "prefill_tokens": cap.active_rows, "proposed_limits_applied": proposed_limits,
        "layers": layers, "head": head, "negative_controls_rejected": controls, "reference_route_isolation": isolation,
        "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_staged_expert_bytes": staging.peak_staged_bytes if staging is not None else None,
        "limits": {"provisional_rel_l2": tap_limit, "mean_kl": kl_limit, "top1": top1_limit},
        "calibrated": floor.other is not None,
        "engine_floor": floor.values,
        "warnings": ([] if floor.other is not None else
                     ["No --floor capture: limits are keptn's provisional figures, not measured on m350."])
                    + ([f"Engine KL floor {floor.values['head']['mean_kl']:.2e} exceeds a tenth of m350's"
                        f" own KL ({_PROVISIONAL_KL:.2e})"]
                       if floor.values.get("head", {}).get("mean_kl", 0) > _PROVISIONAL_KL else []),
    }
    if isolate_mlp:
        # Diagnostic only: reported beside the gate, never added to `failures`.
        report["isolated_mlp"] = {"pass": not isolated_failures, "failures": isolated_failures,
                                  "limit": tap_limit}
    if table:
        report["isolation_table"] = table
    report_path = report_path or out / "parity.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if table:
        report_path.with_suffix(".md").write_text(_table_markdown(table, tap_limit))
    print(json.dumps(report, allow_nan=False))
    if failures:
        raise SystemExit(f"m350 parity gate failed; see {report_path}")


def _table_markdown(table, tap_limit):
    """One row per layer and tap: trainer error (BF16, f32), floors, current and proposed limits."""
    def f(value):
        return "" if value is None else f"{value:.4f}"
    lines = [f"Limits: provisional {tap_limit:.4f}; proposed = max(provisional, 2 x engine floor,"
             " 2 x trainer floor). Isolated MLP: engine ffn_in -> trainer MLP, limit = provisional.", "",
             "| layer | MLP | tap | BF16 err | f32 err | engine floor | trainer floor | current limit"
             " | proposed limit |", "|---|---|---|---|---|---|---|---|---|"]
    names = {"residual": "resid", "ffn_in": "ffn_in", "mlp_out": "mlp_out"}
    for row in table:
        f32, own, proposed = row.get("f32", {}), row.get("trainer_floor", {}), row.get("proposed", {})
        if row.get("isolated_mlp_out") is not None:
            lines.append(f"| {row['layer']} | {row['mlp']} | isolated mlp_out | {f(row['isolated_mlp_out'])}"
                         f" | {f(f32.get('isolated_mlp_out'))} | - | {f(own.get('isolated_mlp_out'))}"
                         f" | {f(tap_limit)} | {f(tap_limit)} |")
        for key, name in names.items():
            if key not in row:
                continue
            f32_key = "residual_rel_l2" if key == "residual" else key
            lines.append(f"| {row['layer']} | {row['mlp']} | {key} | {f(row[key])} | {f(f32.get(f32_key))}"
                         f" | {f(row[f'{key}_engine_floor'])} | {f(own.get(name))} | {f(row[f'{key}_limit'])}"
                         f" | {f(proposed.get(key))} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compare"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--layerwise", action="store_true")
    parser.add_argument("--chained", action="store_true",
                        help="Per-layer loader, but each layer takes the trainer's own output (drift)")
    parser.add_argument("--layers", type=lambda text: sorted({int(x) for x in text.split(",")}),
                        help="Comma-separated layers to run (layer-wise only; skips the head)")
    parser.add_argument("--isolate-mlp", action="store_true",
                        help="Also run each detail layer's MLP on the engine's ffn_in tap (diagnostic, 2^-7)")
    parser.add_argument("--trainer-floor", action="store_true",
                        help="Rerun each layer in f32 for the trainer's BF16-vs-f32 floor")
    parser.add_argument("--proposed-limits", action="store_true",
                        help="Gate resid/ffn_in/mlp_out with max(2^-7, 2 x engine floor, 2 x trainer floor)"
                             " (default off; needs --trainer-floor)")
    parser.add_argument("--report", type=Path, help="Where to write the JSON (default OUT/parity.json)")
    parser.add_argument("--floor", type=Path,
                        help="The EXL3I_MOE_MODE=f16 capture of the same prepared plan (engine floor)")
    parser.add_argument("--tap-limit", type=float, default=_PROVISIONAL_TAP)
    parser.add_argument("--kl-limit", type=float, default=_PROVISIONAL_KL)
    parser.add_argument("--top1-limit", type=float, default=_PROVISIONAL_TOP1)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["base"] != "rad":
        parser.error("Expected an m350 RAD config")
    if args.action == "prepare":
        if args.long and not args.prompt_file:
            parser.error("A long capture requires --prompt-file")
        prepare(cfg, args.out, args.prompt_file.read_text() if args.prompt_file else _DEFAULT_PROMPT, args.long)
    else:
        cfg["rad_expert_decode"] = "triton"
        compare(cfg, args.out, args.tap_limit, args.kl_limit, args.top1_limit, args.layerwise, args.floor,
                chained=args.chained, only_layers=args.layers, isolate_mlp=args.isolate_mlp,
                trainer_floor=args.trainer_floor, proposed_limits=args.proposed_limits, report_path=args.report)


if __name__ == "__main__":
    main()
