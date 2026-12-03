"""Local safetensors access and phase-selective loading for text decoders."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn


class Shards:
    def __init__(self, root: Path):
        self.root = root
        index = root / "model.safetensors.index.json"
        if index.exists():
            self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            name = "model.safetensors"
            with safe_open(root / name, framework="pt") as shard:
                self.files = dict.fromkeys(shard.keys(), name)

    def path(self, key: str) -> Path:
        return self.root / self.files[key]

    def read(self, key: str, expected_shape: torch.Size | None = None) -> Tensor:
        with safe_open(self.path(key), framework="pt") as shard:
            value = shard.get_tensor(key)
        if expected_shape is not None and value.shape != expected_shape:
            raise ValueError(f"Tensor {key} has shape {tuple(value.shape)}, expected {tuple(expected_shape)}")
        return value


def load_text_phase(
    path: Path, model_class, config, *, device: torch.device, dtype: torch.dtype,
    core_start: int, phase: str,
):
    """Read only frozen weights used by this phase, without creating a full CPU copy."""
    if phase not in {"cache", "train"} or not 0 <= core_start < config.num_hidden_layers:
        raise ValueError("Invalid split text load phase or core boundary")
    shards = Shards(path)
    with torch.device("meta"):
        base = model_class(config)
    decoder = base.model
    decoder.rotary_emb = type(decoder.rotary_emb)(config, device=device)

    def load(module: nn.Module, prefix: str, *, tied_source: str | None = None):
        state = {}
        for name, template in module.state_dict().items():
            key = prefix + name
            if key not in shards.files and tied_source is not None:
                key = tied_source
            value = shards.read(key, template.shape)
            state[name] = value.to(
                device=device, dtype=dtype if torch.is_floating_point(value) else value.dtype,
            )
        module.load_state_dict(state, assign=True)

    if phase == "cache":
        load(
            decoder.embed_tokens, "model.embed_tokens.",
            tied_source="lm_head.weight" if config.tie_word_embeddings else None,
        )
    else:
        load(decoder.norm, "model.norm.")
        load(
            base.lm_head, "lm_head.",
            tied_source="model.embed_tokens.weight" if config.tie_word_embeddings else None,
        )
    for index, layer in enumerate(decoder.layers):
        if (index < core_start) == (phase == "cache"):
            load(layer, f"model.layers.{index}.")
        else:
            decoder.layers[index] = nn.Identity()
    return base.requires_grad_(False).eval()
