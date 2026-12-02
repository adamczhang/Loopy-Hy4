"""Adapter-only training checkpoints and section (c) serving artifacts."""

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from .runner import LoopRunner


def _cpu_f32(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {key: value.detach().to(device="cpu", dtype=torch.float32).contiguous() for key, value in tensors.items()}


def _restore(model: LoopRunner, tensors: dict[str, Tensor], config: dict, base: dict[str, str]) -> None:
    if config != model.export_config(base):
        raise ValueError("Adapter metadata does not match this loop and base")
    expected = model.adapter_tensors()
    if expected.keys() != tensors.keys():
        missing = sorted(expected.keys() - tensors.keys())
        extra = sorted(tensors.keys() - expected.keys())
        raise ValueError(f"Adapter key mismatch (missing={missing}, extra={extra})")
    for key, source in tensors.items():
        if source.dtype != torch.float32 or source.shape != expected[key].shape:
            raise ValueError(f"Expected F32 tensor with shape {tuple(expected[key].shape)} for {key}")
    with torch.no_grad():
        for key, source in tensors.items():
            expected[key].copy_(source)


def _optimizer_names(model: LoopRunner, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    names = {id(param): name for name, param in model.adapter_tensors().items()}
    return [[names[id(param)] for param in group["params"]] for group in optimizer.param_groups]


def save_checkpoint(
    path: Path, model: LoopRunner, optimizer: torch.optim.Optimizer, *, step: int, base: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        torch.save(
            {
                "adapter": _cpu_f32(model.adapter_tensors()),
                "loop_config": model.export_config(base),
                "optimizer": optimizer.state_dict(),
                "optimizer_parameter_names": _optimizer_names(model, optimizer),
                "step": step,
            },
            staged,
        )
        staged.replace(path)


def restore_checkpoint(
    path: Path, model: LoopRunner, optimizer: torch.optim.Optimizer, *, base: dict[str, str],
) -> int:
    state = torch.load(path, weights_only=True, map_location="cpu")
    _restore(model, state["adapter"], state["loop_config"], base)
    saved = state["optimizer"]
    names = state.get("optimizer_parameter_names")
    current_names = _optimizer_names(model, optimizer)
    if names is None and len(saved["param_groups"]) == 1:
        # Stages 1 and 2 serialized a single group in export-key order.
        if len(saved["param_groups"][0]["params"]) == len(state["adapter"]):
            names = [list(state["adapter"])]
    if names is None or names == current_names:
        optimizer.load_state_dict(saved)
    else:
        previous = {
            name: saved["state"][index]
            for group, group_names in zip(saved["param_groups"], names, strict=True)
            for index, name in zip(group["params"], group_names, strict=True)
            if index in saved["state"]
        }
        current = optimizer.state_dict()
        current["state"] = {
            index: previous[name]
            for group, group_names in zip(current["param_groups"], current_names, strict=True)
            for index, name in zip(group["params"], group_names, strict=True)
            if name in previous
        }
        optimizer.load_state_dict(current)
    return state["step"]


def _sidecar(path: Path) -> Path:
    if path.suffix != ".safetensors":
        raise ValueError("Adapter path must end in .safetensors")
    return path.with_suffix(".json")


def write_adapter(path: Path, tensors: Mapping[str, Tensor], loop_config: dict) -> None:
    sidecar = _sidecar(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        metadata = staged.with_suffix(".json")
        save_file(_cpu_f32(tensors), staged)
        metadata.write_text(json.dumps({"loop_config": loop_config}, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
        metadata.replace(sidecar)


def export_checkpoint(checkpoint: Path, path: Path) -> None:
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    write_adapter(path, state["adapter"], state["loop_config"])


def read_adapter(path: Path) -> tuple[dict[str, Tensor], dict]:
    config = json.loads(_sidecar(path).read_text(encoding="utf-8"))["loop_config"]
    tensors = load_file(path, device="cpu")
    if any(tensor.dtype != torch.float32 for tensor in tensors.values()):
        raise ValueError("All adapter tensors must be F32")
    return tensors, config


def load_adapter(path: Path, model: LoopRunner, *, base: dict[str, str]) -> None:
    tensors, config = read_adapter(path)
    _restore(model, tensors, config, base)
