import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .artifacts import export_checkpoint, restore_checkpoint, save_checkpoint
from .config import LoopConfig
from .data import TrainingData
from .model import Qwen2Backend
from .objective import LossConfig, training_loss
from .optimizer import OptimizerConfig, build_optimizer, cosine_lr_multiplier
from .prelude import PreludeCache
from .runner import LoopRunner


def _accumulations(rows, token_budget: int):
    batch, tokens = [], 0
    for row in rows:
        batch.append(row)
        tokens += len(row.ids)
        if tokens >= token_budget:
            yield batch, tokens
            batch, tokens = [], 0


def _execution(cfg: dict):
    device = torch.device(cfg["device"])
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    return device, dtype


def _base_identity(cfg: dict) -> dict[str, str]:
    base = cfg["base"]
    if isinstance(base, dict):
        return base
    if base not in ("fp8", "rad"):
        raise ValueError("Hy4 base must be 'fp8' or 'rad'")
    identity = {"repo": cfg["base_repo"], "revision": cfg["base_revision"]}
    if base == "rad":
        identity["sha256"] = cfg["rad_sha256"].lower()
    return identity


def _cache_handle(root: Path, cfg: dict, loop: LoopConfig, *, create: bool = False):
    return PreludeCache(
        root, base=_base_identity(cfg), core_start=loop.core_start, dtype=cfg["dtype"],
        fp8_fnuz=cfg.get("fp8_fnuz", False), create=create,
    )


def _stage_bytes(cfg: dict) -> int | None:
    """Device budget for packed expert banks (`rad_expert_stage_gb`, decimal GB); None keeps all leased banks."""
    value = cfg.get("rad_expert_stage_gb")
    if value is None:
        return None
    if value < 0:
        raise ValueError("rad_expert_stage_gb must be non-negative")
    return int(value * 1e9)


def _load_backend(cfg: dict, loop: LoopConfig, phase: str, *, force_rad_recheck: bool = False, layer_stop: int | None = None):
    device, dtype = _execution(cfg)
    architecture = cfg.get("arch", "qwen2")
    base = cfg.get("base")
    if isinstance(base, str) and (architecture != "hyv4flash" or base not in ("fp8", "rad")):
        raise ValueError("The fp8 and rad base switches require Hy4")
    if base == "rad":
        if cfg.get("fp8_fnuz", False):
            raise ValueError("RAD base is incompatible with FP8 fnuz conversion")
        if cfg.get("engram_eps", "f32") != "f32":
            raise ValueError("Hy4 RAD requires f32 Engram epsilon")
        from .hy4_rad import load_hy4_rad

        identity = _base_identity(cfg)
        return load_hy4_rad(
            Path(cfg["rad_path"]), device=device, dtype=dtype, core_start=loop.core_start,
            phase=phase, expected_sha256=identity["sha256"], revision=identity["revision"],
            force_recheck=force_rad_recheck, expert_decode=cfg.get("rad_expert_decode", "cpu"),
            layer_stop=layer_stop, expert_stage_bytes=_stage_bytes(cfg),
        )
    if force_rad_recheck:
        raise ValueError("--verify-rad-sha256 requires a RAD base")
    path = Path(cfg["model_path"])
    if architecture == "hyv4flash":
        from .hy4_weights import load_hy4

        return load_hy4(
            path, device=device, dtype=dtype, core_start=loop.core_start, phase=phase,
            fp8_fnuz=cfg.get("fp8_fnuz", False),
        )
    if architecture == "deepseek_v3":
        from .moonlight import MoonlightBackend

        return MoonlightBackend.from_local(path, dtype, phase=phase, core_start=loop.core_start, device=device)
    if architecture == "qwen2":
        return Qwen2Backend.from_local(path, dtype, phase=phase, core_start=loop.core_start, device=device)
    raise ValueError(f"Unknown decoder architecture: {architecture}")


def _training_data(path: Path, cfg: dict, loss: LossConfig) -> TrainingData:
    return TrainingData.open(
        path, tokenizer_dir=Path(cfg.get("tokenizer_path") or cfg["model_path"]),
        seq_len=cfg["seq_len"], stop_ids=loss.stop_ids, marker_ids=cfg.get("think_token_ids"),
        tokenizer_sha256=cfg["tokenizer_sha256"] if cfg.get("base") == "rad" else None,
    )


def _prepare_cache(args: argparse.Namespace) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    loop = LoopConfig(**cfg["loop"])
    device, _ = _execution(cfg)
    data = _training_data(args.data, cfg, LossConfig(**cfg["loss"]))
    backend = _load_backend(cfg, loop, "cache", force_rad_recheck=args.verify_rad_sha256)
    backend.validate_loop(loop.core_start, loop.core_end)
    cache = _cache_handle(args.cache_dir, cfg, loop, create=True)
    rows = data.rows(vocab_size=backend.vocab_size)
    start = time.monotonic()
    total = 0
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            ids = row.ids
            if not cache.contains(ids):
                batch_ids = torch.tensor([ids], device=device)
                anchor, context = backend.prelude(batch_ids, None, loop.core_start)
                cache.write(ids, anchor, backend.cache_lookups(context))
            total += len(ids)
            if index % 100 == 0:
                print(json.dumps({"cached_rows": index, "tokens": total, "seconds": time.monotonic() - start}), flush=True)
    print(json.dumps({"cached_rows": index, "tokens": total, "seconds": time.monotonic() - start}), flush=True)


def _check_hy4_reference(args: argparse.Namespace) -> None:
    from .hy4_reference import check_pr_parity

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("arch") != "hyv4flash":
        raise ValueError("check-hy4-reference requires a Hy4 config")
    loop = LoopConfig(**cfg["loop"])
    data = _training_data(args.data, cfg, LossConfig(**cfg["loss"]))
    device, _ = _execution(cfg)
    backend = _load_backend(cfg, loop, "online", force_rad_recheck=args.verify_rad_sha256)
    row = next(data.rows(vocab_size=backend.vocab_size))
    ids = torch.tensor([row.ids[:512]], device=device)
    model = LoopRunner(backend, loop).eval()
    maximum = check_pr_parity(model, ids)
    print(json.dumps({"pr_t1_tokens": ids.shape[1], "pr_t1_max_hidden_delta": maximum}), flush=True)


def _preflight(model: LoopRunner, ids: torch.Tensor, prelude) -> None:
    with torch.no_grad():
        if prelude is None:
            probe = ids[:, :8]
            student, _ = model.hidden_states(probe, passes=model.config.t_max)
            teacher, _ = model.hidden_states(probe, passes=1)
        else:
            student, teacher = model.hidden_from_anchor(*prelude, passes=model.config.t_max, return_teacher=True)
        try:
            torch.testing.assert_close(student, teacher, atol=1e-6, rtol=0)
        except AssertionError:
            if student.dtype != torch.bfloat16:
                raise
            maximum = (student.float() - teacher.float()).abs().max()
            total = student.new_zeros((), dtype=torch.float32)
            for student_chunk, teacher_chunk in zip(student.split(64, dim=1), teacher.split(64, dim=1)):
                student_logp = F.log_softmax(model.backend.head(student_chunk).float(), dim=-1)
                teacher_logp = F.log_softmax(model.backend.head(teacher_chunk).float(), dim=-1)
                total += F.kl_div(student_logp, teacher_logp, log_target=True, reduction="sum")
            mean_kl = float(total / (student.shape[0] * student.shape[1]))
            print(json.dumps({"init_max_hidden_delta": float(maximum), "init_logits_kl": mean_kl}), flush=True)
            if not torch.isfinite(maximum) or not mean_kl < 1e-5:
                raise
        logits = model.backend.head(student[:, -1:])
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits in the stock parity pre-flight")


def _train(args: argparse.Namespace) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    loop = LoopConfig(**cfg["loop"])
    loss_cfg = LossConfig(**cfg["loss"])
    opt_cfg = OptimizerConfig(**{"learning_rate": cfg.get("learning_rate", 1e-4), **cfg.get("optimizer", {})})
    checkpoint_every = cfg.get("checkpoint_every", 25) if args.checkpoint_every is None else args.checkpoint_every
    device, _ = _execution(cfg)
    token_budget = cfg.get("tokens_per_step", 1)
    if min(args.steps, token_budget) < 1 or checkpoint_every < 0 or args.min_tokens_per_second < 0:
        raise ValueError("Invalid step count, token budget, checkpoint interval or throughput floor")
    if cfg.get("arch") == "deepseek_v3" and device.type == "cuda" and not args.cache_dir:
        raise ValueError("Single-device Moonlight training requires --cache-dir")

    stop = args.steps if args.stop_after is None else args.stop_after
    if not 1 <= stop <= args.steps:
        raise ValueError("--stop-after must be positive and within --steps")

    data = _training_data(args.data, cfg, loss_cfg)
    cache = _cache_handle(args.cache_dir, cfg, loop) if args.cache_dir else None
    torch.manual_seed(cfg["seed"])
    backend = _load_backend(
        cfg, loop, "train" if cache else "online", force_rad_recheck=args.verify_rad_sha256,
    )
    rows = data.rows(vocab_size=backend.vocab_size, repeat=True)
    batches = _accumulations(rows, token_budget)
    model = LoopRunner(backend, loop).train()
    optimizer, gates, loras = build_optimizer(model.adapter_tensors(), opt_cfg)
    start = restore_checkpoint(args.resume, model, optimizer, base=_base_identity(cfg)) if args.resume else 0
    if not 0 <= start < args.steps:
        raise ValueError("--steps must be greater than the resumed step")

    if stop <= start:
        raise ValueError("--stop-after must be after the resumed step")

    window_tokens, window_seconds = 0, 0.0
    for step, (rows, tokens) in enumerate(itertools.islice(batches, start, stop), start=start + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_mult = cosine_lr_multiplier(step - 1, args.steps, opt_cfg)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_mult
        passes = random.Random(cfg["seed"] + step).choice(loop.train_passes or (loop.T,))
        totals = {}
        tick = time.monotonic()
        for index, row in enumerate(rows):
            ids = row.ids
            batch_ids = torch.tensor([ids], device=device)
            loss_mask = torch.tensor([row.loss_mask], device=device, dtype=torch.bool)
            think_mask = (
                torch.tensor([row.think_mask], device=device, dtype=torch.bool)
                if row.think_mask is not None else None
            )
            answer_mask = torch.arange(len(ids), device=device).unsqueeze(0) >= row.prompt_len
            prelude = None
            if cache:
                anchor, lookups = cache.read(ids, device)
                prelude = backend.resume_prelude(batch_ids, anchor, lookups, loop.core_start)
            if step == 1 and index == 0:
                _preflight(model, batch_ids, prelude)
                tick = time.monotonic()
            losses = training_loss(
                model, batch_ids, loss_mask, loss_cfg, prelude=prelude, think_mask=think_mask,
                answer_mask=answer_mask, passes=passes,
            )
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError(f"Non-finite loss at step {step}")
            (losses["loss"] / len(rows)).backward()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) / len(rows)
        gate_norm = torch.nn.utils.clip_grad_norm_(gates, opt_cfg.gate_clip_norm, error_if_nonfinite=True)
        lora_norm = torch.nn.utils.clip_grad_norm_(loras, opt_cfg.lora_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - tick
        window_tokens += tokens
        window_seconds += elapsed
        log = {
            "step": step, "passes": passes, "lr_mult": lr_mult, "gate_grad_norm": float(gate_norm),
            "lora_grad_norm": float(lora_norm), **totals,
        }
        if cfg.get("arch") == "hyv4flash" or args.min_tokens_per_second:
            log.update(tokens=tokens, seconds=elapsed, tokens_per_second=tokens / elapsed)
        print(json.dumps(log), flush=True)
        if step == min(start + 10, stop) and args.min_tokens_per_second:
            rate = window_tokens / window_seconds
            if rate < args.min_tokens_per_second:
                raise RuntimeError(f"Throughput {rate:.1f} tok/s below floor {args.min_tokens_per_second:g} tok/s")
        if checkpoint_every and step % checkpoint_every == 0 and step < stop:
            path = args.checkpoint.with_stem(f"{args.checkpoint.stem}-step-{step}")
            save_checkpoint(path, model, optimizer, step=step, base=_base_identity(cfg))

    save_checkpoint(args.checkpoint, model, optimizer, step=stop, base=_base_identity(cfg))
    if device.type == "cuda" and cfg.get("arch") == "hyv4flash":
        print(json.dumps({
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and export a frozen-decoder loop adapter")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Run SFT and online T=1 distillation on local JSONL")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--data", required=True, type=Path, help="Shard directory or its manifest.json")
    train.add_argument("--steps", required=True, type=int, help="Total optimizer steps, including resumed steps")
    train.add_argument("--stop-after", type=int, help="End this attempt at this step without changing the LR horizon")
    train.add_argument("--checkpoint", required=True, type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--cache-dir", type=Path)
    train.add_argument("--checkpoint-every", type=int, help="Override config interval (default 25, 0 disables)")
    train.add_argument("--min-tokens-per-second", type=float, default=0.0)
    cache = commands.add_parser("cache", help="Cache frozen prelude anchors and any coda Engram rows")
    cache.add_argument("--config", required=True, type=Path)
    cache.add_argument("--data", required=True, type=Path, help="Shard directory or its manifest.json")
    cache.add_argument("--cache-dir", required=True, type=Path)
    parity = commands.add_parser("check-hy4-reference", help="Check one Hy4 T=1 row against PR 50903")
    parity.add_argument("--config", required=True, type=Path)
    parity.add_argument("--data", required=True, type=Path, help="Shard directory or its manifest.json")
    for command in (train, cache, parity):
        command.add_argument("--verify-rad-sha256", action="store_true",
                             help="Re-hash the RAD file even when the verification marker matches")
    export = commands.add_parser("export", help="Convert a training checkpoint into the plugin format")
    export.add_argument("--checkpoint", required=True, type=Path)
    export.add_argument("--output", default=Path("ckpt_final.safetensors"), type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        _train(args)
    elif args.command == "cache":
        _prepare_cache(args)
    elif args.command == "check-hy4-reference":
        _check_hy4_reference(args)
    else:
        export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
