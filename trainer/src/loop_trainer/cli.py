import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch

from .artifacts import export_checkpoint, restore_checkpoint, save_checkpoint
from .config import LoopConfig
from .model import Qwen2Backend
from .objective import LossConfig, training_loss
from .optimizer import OptimizerConfig, build_optimizer, cosine_lr_multiplier
from .prelude import PreludeCache
from .runner import LoopRunner


def _think_mask(row: dict, ids: list[int], marker_ids: tuple[int, int] | None) -> list[bool] | None:
    # The token at the opening marker predicts the first reasoning token. The
    # token immediately before the closing marker predicts the end of thinking.
    prompt_len = row["prompt_len"]
    first_predictor = max(0, prompt_len - 1)
    explicit = row.get("think_mask")
    if explicit is not None:
        if (
            not isinstance(explicit, list) or len(explicit) != len(row["ids"])
            or any(x not in (0, 1) for x in explicit)
            or any(explicit[:first_predictor]) or any(explicit[len(ids):])
            or (row.get("think") is False and any(explicit))
        ):
            raise ValueError("think_mask must mark only token-aligned assistant reasoning positions")
        return explicit[:len(ids)]
    if row.get("think") is not True or marker_ids is None:
        return None
    begin, end = marker_ids
    try:
        start = ids.index(begin, first_predictor)
        stop = ids.index(end, start + 1)
    except ValueError:
        return None
    return [start <= index < stop for index in range(len(ids))]


def _training_rows(path: Path, seq_len: int, vocab_size: int, marker_ids=None):
    seen = False
    with path.open(encoding="utf-8") as rows:
        for number, line in enumerate(rows, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                length, prompt_len = row["length"], row["prompt_len"]
                ids, mask = row["ids"], row["loss_mask"]
                if not (
                    type(length) is int and type(prompt_len) is int
                    and 0 <= prompt_len <= length
                    and 2 <= length <= seq_len
                    and length <= len(ids) == len(mask)
                    and row["teacher_span"] == [prompt_len, length]
                    and row.get("split", "train") == "train"
                ):
                    raise ValueError("Invalid length, prompt boundary, mask size or split")
                ids, mask = ids[:length], mask[:length]
                if any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
                    raise ValueError("Token id outside model vocabulary")
                if mask not in ([0] * length, [0] * prompt_len + [1] * (length - prompt_len)):
                    raise ValueError("CE mask must cover the response or be all zero")
                think_mask = _think_mask(row, ids, marker_ids)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            seen = True
            yield ids, mask, think_mask
    if not seen:
        raise ValueError(f"No training rows in {path}")


def _repeat_rows(path: Path, seq_len: int, vocab_size: int, marker_ids):
    while True:
        yield from _training_rows(path, seq_len, vocab_size, marker_ids)


def _accumulations(rows, token_budget: int):
    batch, tokens = [], 0
    for row in rows:
        batch.append(row)
        tokens += len(row[0])
        if tokens >= token_budget:
            yield batch, tokens
            batch, tokens = [], 0


def _execution(cfg: dict):
    device = torch.device(cfg["device"])
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    return device, dtype


def _cache_handle(root: Path, cfg: dict, loop: LoopConfig, *, create: bool = False):
    return PreludeCache(
        root, base=cfg["base"], core_start=loop.core_start, dtype=cfg["dtype"],
        fp8_fnuz=cfg.get("fp8_fnuz", False), create=create,
    )


def _load_backend(cfg: dict, loop: LoopConfig, phase: str):
    device, dtype = _execution(cfg)
    path = Path(cfg["model_path"])
    architecture = cfg.get("arch", "qwen2")
    if architecture == "hyv4flash":
        from .hy4_weights import load_hy4

        return load_hy4(
            path, device=device, dtype=dtype, core_start=loop.core_start, phase=phase,
            fp8_fnuz=cfg.get("fp8_fnuz", False),
        )
    if architecture == "deepseek_v3":
        from .moonlight import MoonlightBackend

        return MoonlightBackend.from_local(path, dtype).to(device)
    if architecture == "qwen2":
        return Qwen2Backend.from_local(path, dtype).to(device)
    raise ValueError(f"Unknown decoder architecture: {architecture}")


def _prepare_cache(args: argparse.Namespace) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("arch") != "hyv4flash":
        raise ValueError("Prelude cache is supported for Hy4")
    loop = LoopConfig(**cfg["loop"])
    device, _ = _execution(cfg)
    backend = _load_backend(cfg, loop, "cache")
    backend.validate_loop(loop.core_start, loop.core_end)
    cache = _cache_handle(args.cache_dir, cfg, loop, create=True)
    rows = _training_rows(args.data, cfg["seq_len"], backend.vocab_size)
    start = time.monotonic()
    total = 0
    with torch.no_grad():
        for index, (ids, _, _) in enumerate(rows, 1):
            if not cache.contains(ids):
                batch_ids = torch.tensor([ids], device=device)
                anchor, context = backend.prelude(batch_ids, None, loop.core_start)
                cache.write(ids, anchor, context.lookups)
            total += len(ids)
            if index % 100 == 0:
                print(json.dumps({"cached_rows": index, "tokens": total, "seconds": time.monotonic() - start}), flush=True)
    print(json.dumps({"cached_rows": index, "tokens": total, "seconds": time.monotonic() - start}), flush=True)


def _preflight(model: LoopRunner, ids: torch.Tensor, prelude) -> None:
    with torch.no_grad():
        if prelude is None:
            probe = ids[:, :8]
            student, _ = model.hidden_states(probe, passes=model.config.t_max)
            teacher, _ = model.hidden_states(probe, passes=1)
        else:
            student, teacher = model.hidden_from_anchor(*prelude, passes=model.config.t_max, return_teacher=True)
        torch.testing.assert_close(student, teacher, atol=1e-6, rtol=0)
        logits = model.backend.head(student[:, -1:])
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits in the stock parity pre-flight")


def _train(args: argparse.Namespace) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    loop = LoopConfig(**cfg["loop"])
    loss_cfg = LossConfig(**cfg["loss"])
    opt_cfg = OptimizerConfig(**{"learning_rate": cfg.get("learning_rate", 1e-4), **cfg.get("optimizer", {})})
    checkpoint_every = cfg.get("checkpoint_every", 25) if args.checkpoint_every is None else args.checkpoint_every
    marker_ids = cfg.get("think_token_ids")
    if marker_ids is not None and (len(marker_ids) != 2 or len(set(marker_ids)) != 2):
        raise ValueError("think_token_ids must contain distinct opening and closing IDs")
    device, _ = _execution(cfg)
    token_budget = cfg.get("tokens_per_step", 1)
    if min(args.steps, token_budget) < 1 or checkpoint_every < 0 or args.min_tokens_per_second < 0:
        raise ValueError("Invalid step count, token budget, checkpoint interval or throughput floor")
    if args.cache_dir and cfg.get("arch") != "hyv4flash":
        raise ValueError("Prelude cache is supported for Hy4")

    cache = _cache_handle(args.cache_dir, cfg, loop) if args.cache_dir else None
    torch.manual_seed(cfg["seed"])
    backend = _load_backend(cfg, loop, "train" if cache else "online")
    rows = _repeat_rows(args.data, cfg["seq_len"], backend.vocab_size, marker_ids)
    batches = _accumulations(rows, token_budget)
    model = LoopRunner(backend, loop).train()
    optimizer, gates, loras = build_optimizer(model.adapter_tensors(), opt_cfg)
    start = restore_checkpoint(args.resume, model, optimizer, base=cfg["base"]) if args.resume else 0
    if not 0 <= start < args.steps:
        raise ValueError("--steps must be greater than the resumed step")

    window_tokens, window_seconds = 0, 0.0
    for step, (rows, tokens) in enumerate(itertools.islice(batches, start, args.steps), start=start + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_mult = cosine_lr_multiplier(step - 1, args.steps, opt_cfg)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_mult
        passes = random.Random(cfg["seed"] + step).choice(loop.train_passes or (loop.T,))
        totals = {}
        tick = time.monotonic()
        for index, (ids, mask, think) in enumerate(rows):
            batch_ids = torch.tensor([ids], device=device)
            loss_mask = torch.tensor([mask], device=device, dtype=torch.bool)
            think_mask = torch.tensor([think], device=device, dtype=torch.bool) if think is not None else None
            prelude = None
            if cache:
                anchor, lookups = cache.read(ids, device)
                prelude = backend.resume_prelude(batch_ids, anchor, lookups, loop.core_start)
            if step == 1 and index == 0:
                _preflight(model, batch_ids, prelude)
                tick = time.monotonic()
            losses = training_loss(
                model, batch_ids, loss_mask, loss_cfg, prelude=prelude, think_mask=think_mask, passes=passes,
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
        if step <= 10 and step == min(10, args.steps) and args.min_tokens_per_second:
            rate = window_tokens / window_seconds
            if rate < args.min_tokens_per_second:
                raise RuntimeError(f"Throughput {rate:.1f} tok/s below floor {args.min_tokens_per_second:g} tok/s")
        if checkpoint_every and step % checkpoint_every == 0 and step < args.steps:
            path = args.checkpoint.with_stem(f"{args.checkpoint.stem}-step-{step}")
            save_checkpoint(path, model, optimizer, step=step, base=cfg["base"])

    save_checkpoint(args.checkpoint, model, optimizer, step=args.steps, base=cfg["base"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and export a frozen-decoder loop adapter")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Run SFT and online T=1 distillation on local JSONL")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--steps", required=True, type=int, help="Total optimizer steps, including resumed steps")
    train.add_argument("--checkpoint", required=True, type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--cache-dir", type=Path)
    train.add_argument("--checkpoint-every", type=int, help="Override config interval (default 25, 0 disables)")
    train.add_argument("--min-tokens-per-second", type=float, default=0.0)
    cache = commands.add_parser("cache", help="Cache frozen Hy4 prelude anchors and coda Engram rows")
    cache.add_argument("--config", required=True, type=Path)
    cache.add_argument("--data", required=True, type=Path)
    cache.add_argument("--cache-dir", required=True, type=Path)
    export = commands.add_parser("export", help="Convert a training checkpoint into the plugin format")
    export.add_argument("--checkpoint", required=True, type=Path)
    export.add_argument("--output", default=Path("ckpt_final.safetensors"), type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        _train(args)
    elif args.command == "cache":
        _prepare_cache(args)
    else:
        export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
