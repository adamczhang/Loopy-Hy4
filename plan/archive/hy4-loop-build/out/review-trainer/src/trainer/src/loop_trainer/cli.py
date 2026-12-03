import argparse
import itertools
import json
from pathlib import Path

import torch

from .artifacts import export_checkpoint, restore_checkpoint, save_checkpoint
from .config import LoopConfig
from .model import Qwen2Backend
from .objective import LossConfig, training_loss
from .runner import LoopRunner


def _training_rows(path: Path, seq_len: int, vocab_size: int):
    while True:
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
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                seen = True
                yield ids, mask
        if not seen:
            raise ValueError(f"No training rows in {path}")


def _train(args: argparse.Namespace) -> None:
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    loop = LoopConfig(**cfg["loop"])
    loss_cfg = LossConfig(**cfg["loss"])
    device = torch.device(cfg["device"])
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    torch.manual_seed(cfg["seed"])
    backend = Qwen2Backend.from_local(Path(cfg["model_path"]), dtype)
    batches = _training_rows(args.data, cfg["seq_len"], backend.vocab_size)
    model = LoopRunner(backend, loop).to(device).train()
    optimizer = torch.optim.AdamW(model.adapter_tensors().values(), lr=cfg["learning_rate"], betas=(0.9, 0.95))
    start = restore_checkpoint(args.resume, model, optimizer, base=cfg["base"]) if args.resume else 0
    if not 0 <= start < args.steps:
        raise ValueError("--steps must be greater than the resumed step")

    for step, (ids, mask) in enumerate(itertools.islice(batches, start, args.steps), start=start + 1):
        ids = torch.tensor([ids], device=device)
        mask = torch.tensor([mask], device=device, dtype=torch.bool)
        if step == 1:
            with torch.no_grad():
                probe = ids[:, :8]
                torch.testing.assert_close(model(probe), model(probe, passes=1), atol=1e-6, rtol=0)
        optimizer.zero_grad(set_to_none=True)
        losses = training_loss(model, ids, mask, loss_cfg)
        if not torch.isfinite(losses["loss"]):
            raise RuntimeError(f"Non-finite loss at step {step}")
        losses["loss"].backward()
        optimizer.step()
        print(json.dumps({"step": step, **{key: float(value.detach()) for key, value in losses.items()}}))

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
    export = commands.add_parser("export", help="Convert a training checkpoint into the plugin format")
    export.add_argument("--checkpoint", required=True, type=Path)
    export.add_argument("--output", default=Path("ckpt_final.safetensors"), type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        _train(args)
    else:
        export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
