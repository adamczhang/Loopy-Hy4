"""Check initialized T=1 and profile two T=3 adapter updates."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from loop_trainer.cli import _accumulations, _cache_handle, _load_backend, _training_data
from loop_trainer.config import LoopConfig
from loop_trainer.objective import LossConfig, training_loss
from loop_trainer.optimizer import OptimizerConfig, build_optimizer
from loop_trainer.runner import LoopRunner

from m350_parity import Capture


class DecodeProfile:
    def __init__(self):
        self.visits = []

    @contextmanager
    def visit(self, layer, phase):
        pairs = []
        self.visits.append((layer, phase, pairs))
        self.current = pairs
        yield

    @contextmanager
    def decode(self, experts=1):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.current.append((start, end, experts))

    def total_ms(self):
        return sum(a.elapsed_time(b) for _, _, pairs in self.visits for a, b, _ in pairs)

    def report(self):
        grouped = defaultdict(list)
        for layer, phase, pairs in self.visits:
            grouped[layer, phase].append((sum(a.elapsed_time(b) for a, b, _ in pairs), len(pairs),
                                          sum(experts for _, _, experts in pairs)))
        return [
            {"layer": layer, "phase": phase, "visits": len(visits),
             "decode_ms_mean": mean(ms for ms, _, _ in visits),
             "decode_ms_max": max(ms for ms, _, _ in visits),
             "decode_launches_mean": mean(count for _, count, _ in visits),
             "decoded_experts_mean": mean(experts for _, _, experts in visits)}
            for (layer, phase), visits in sorted(grouped.items())
        ]


def prepare(backend, cache, row, device, core_start):
    ids = torch.tensor([row.ids], device=device)
    anchor, lookups = cache.read(row.ids, device)
    return ids, backend.resume_prelude(ids, anchor, lookups, core_start)


@torch.no_grad()
def check_t1(model, ids, prelude):
    anchor, context = prelude
    # Run an independent stock traversal. Runner's T=1 return_teacher uses the same object.
    student, _ = model.hidden_from_anchor(anchor, context, passes=1)
    teacher = anchor
    for layer in range(model.config.core_start, len(model.backend.layers)):
        teacher = model.backend.run_layer(layer, teacher, context, 0)
    torch.testing.assert_close(student.view(torch.int16), teacher.view(torch.int16), atol=0, rtol=0)
    for actual, target in zip(student.split(64, dim=1), teacher.split(64, dim=1)):
        logits = model.backend.head(actual)
        assert torch.isfinite(logits).all(), "Non-finite T=1 logits"
        torch.testing.assert_close(logits.view(torch.int32), model.backend.head(target).view(torch.int32),
                                   atol=0, rtol=0)
    print(json.dumps({"t1_bit_exact": True, "t1_tokens": ids.shape[1]}), flush=True)


def _step(model, optimizer, gates, loras, opt_cfg, loss_cfg, items, *, device, passes):
    optimizer.zero_grad(set_to_none=True)
    started = perf_counter()
    losses = []
    for row, ids, prelude in items:
        mask = torch.tensor([row.loss_mask], dtype=torch.bool, device=device)
        think = None if row.think_mask is None else torch.tensor([row.think_mask], dtype=torch.bool, device=device)
        answer = torch.arange(ids.shape[1], device=device)[None, :] >= row.prompt_len
        loss = training_loss(model, ids, mask, loss_cfg, passes=passes, prelude=prelude,
                             think_mask=think, answer_mask=answer)["loss"]
        (loss / len(items)).backward()
        losses.append(loss.detach())
    gate_norm = torch.nn.utils.clip_grad_norm_(gates, opt_cfg.gate_clip_norm, error_if_nonfinite=True)
    lora_norm = torch.nn.utils.clip_grad_norm_(loras, opt_cfg.lora_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    return elapsed, float(torch.stack(losses).mean()), float(gate_norm), float(lora_norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-capture", type=Path, help="Use the short TP2 capture's post-Engram anchor")
    parser.add_argument("--tokens", type=int, default=32768, help="Full-model gradient accumulation token budget")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--budget-gb", type=float, help="Torch reserved memory ceiling in decimal GB")
    parser.add_argument("--stage-gb", type=float,
                        help="Device budget for packed expert banks in decimal GB (local default 4; "
                             "full-model default: the config's rad_expert_stage_gb, else unbounded)")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    local = args.local_capture is not None
    budget_gb = args.budget_gb if args.budget_gb is not None else (30 if local else 128)
    if cfg["base"] != "rad" or args.passes < 2 or args.tokens < 1 or budget_gb <= 0:
        parser.error("Expected m350 RAD, at least two training passes, and positive budgets")
    if not local and (args.data is None or args.cache_dir is None):
        parser.error("A full-model check requires --data and --cache-dir")
    cfg["rad_expert_decode"] = "triton"
    if args.stage_gb is not None:
        cfg["rad_expert_stage_gb"] = args.stage_gb
    elif local:
        # Lease two layers' banks at a time; evicted banks re-stage from a pinned host copy.
        cfg["rad_expert_stage_gb"] = 4.0
    device = torch.device(cfg["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("The training check requires a ROCm/CUDA device")
    torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    torch.manual_seed(cfg["seed"])
    loop_args = dict(cfg["loop"])
    if local:
        # Keep 11–20. The real frozen head provides the objective for this diagnostic.
        loop_args["coda_lora_layers"] = 0
    loop, loss_cfg = LoopConfig(**loop_args), LossConfig(**cfg["loss"])
    torch.cuda.reset_peak_memory_stats(device)
    backend = _load_backend(cfg, loop, "train", layer_stop=loop.core_end if local else None)
    model = LoopRunner(backend, loop).train()
    opt_cfg = OptimizerConfig(**{"learning_rate": cfg["learning_rate"], **cfg.get("optimizer", {})})
    optimizer, gates, loras = build_optimizer(model.adapter_tensors(), opt_cfg)
    if local:
        cap = Capture(args.local_capture, device)
        ids = torch.tensor(cap.ids[:cap.active_rows], dtype=torch.long, device=device)[None, :]
        anchor = cap.tap(f"stream_in.{loop.core_start}", backend.hidden_size * backend.hc_mult)[None, :]
        prelude = anchor, backend._context(ids, None, anchor, {})
        row = SimpleNamespace(loss_mask=[True] * cap.active_rows, think_mask=None, prompt_len=1)
        items = [(row, ids, prelude)]
        tokens = cap.active_rows
    else:
        data = _training_data(args.data, cfg, loss_cfg)
        cache = _cache_handle(args.cache_dir, cfg, loop)
        rows, tokens = next(_accumulations(data.rows(vocab_size=backend.vocab_size, repeat=True), args.tokens))
        items = [(row, *prepare(backend, cache, row, device, loop.core_start)) for row in rows]
    check_t1(model, *items[0][1:])

    profile = DecodeProfile()
    provider = backend.layers[loop.core_start].mlp.experts.provider
    # Warm the T=3 paths before either measured step.
    provider.decode_profile = None
    _step(model, optimizer, gates, loras, opt_cfg, loss_cfg, items[:1], device=device, passes=args.passes)
    provider.decode_profile = profile
    profiled, _, _, _ = _step(model, optimizer, gates, loras, opt_cfg, loss_cfg, items,
                              device=device, passes=args.passes)
    provider.decode_profile = None
    elapsed, loss, gate_norm, lora_norm = _step(model, optimizer, gates, loras, opt_cfg, loss_cfg, items,
                                                device=device, passes=args.passes)
    all_hit_ms = None
    if local:
        bank = backend.layers[loop.core_start].mlp.experts
        # Alternate a 511-hit lease with the full 512-hit lease so no cached decode is timed.
        samples = []
        for _ in range(5):
            with provider.grouped_scratch(bank, tuple(range(511)), "benchmark"):
                pass
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with provider.grouped_scratch(bank, tuple(range(512)), "benchmark"):
                pass
            end.record()
            samples.append((start, end))
        torch.cuda.synchronize(device)
        all_hit_ms = mean(start.elapsed_time(end) for start, end in samples)
    staging = provider._device_experts
    reserved = torch.cuda.max_memory_reserved(device)
    allocated = torch.cuda.max_memory_allocated(device)
    budget = int(budget_gb * 1e9)
    fraction = profile.total_ms() / (1000 * profiled)
    throughput = tokens / elapsed
    print(json.dumps({
        "scope": "local core layers only" if local else "MI300X full train path",
        "train_passes": args.passes, "tokens": tokens, "documents": len(items), "seconds": elapsed,
        "tokens_per_second_unprofiled": throughput, "seconds_profiled": profiled, "decode_share": fraction,
        "loss": loss, "gate_grad_norm": gate_norm, "lora_grad_norm": lora_norm,
        "layer11_all_512_decode_ms": all_hit_ms,
        "peak_torch_allocated_bytes": allocated, "peak_torch_reserved_bytes": reserved,
        "budget_bytes": budget, "within_budget": reserved <= budget,
        "expert_stage_budget_bytes": staging.budget_bytes, "peak_staged_expert_bytes": staging.peak_staged_bytes,
        "registered_expert_bytes": staging.registered_bytes, "expert_stage_count": staging.stage_count,
        "expert_stage_bytes_total": staging.stage_bytes_total, "expert_stage_host_seconds": staging.stage_seconds,
        "decode_per_layer_visit": profile.report(),
    }))
    if (reserved > budget or not torch.isfinite(torch.tensor(loss)) or lora_norm == 0
            or (not local and (throughput < 200 or fraction > 0.10))):
        raise SystemExit("Training check missed a memory, loss, gradient, throughput or decode-share gate")


if __name__ == "__main__":
    main()
