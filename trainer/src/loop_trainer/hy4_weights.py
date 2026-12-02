"""Stream the released Hy4 text weights from local safetensors shards."""

import json

import numpy as np
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .fp8 import FP8Experts, dequant_fp8_block_single, to_e4m3fnuz
from .hy4 import Hy4Backend
from .hy4_config import Hy4Config
from .hy4_layers import HYV4FlashEngramLayer
from .weights import Shards

# Inverse of the text-module renames in PR #50903's conversion_mapping.py.
_SOURCE_NAMES = {
    "self_attn.sinks": "self_attn.learnable_sink_param",
    "self_attn.gate_proj.weight": "self_attn.linear_gate.weight",
    "post_self_attn_layernorm.weight": "self_attn.post_proj_norm.weight",
    "post_mlp_layernorm.weight": "mlp.post_fc2_norm.weight",
    "mlp.gate.projection.weight": "mlp.gate.weight",
    "mlp.pre_expert_proj.weight": "mlp.routed_expert_down_proj.weight",
    "mlp.post_expert_proj.weight": "mlp.routed_expert_up_proj.weight",
    "hc_fn": "hc_head_fn",
    "hc_base": "hc_head_base",
    "hc_scale": "hc_head_scale",
    **{
        f"{module}.{name}": f"{source}.hc_pre.hc_{name}"
        for module, source in (("attn_hc", "hc_attn_layer"), ("ffn_hc", "hc_mlp_layer"))
        for name in ("fn", "base", "scale")
    },
}
_TABLE = "multi_head_embedding.embedding.weight"
_FP8 = torch.float8_e4m3fn


class _Shards(Shards):
    def module(
        self, module: nn.Module, prefix: str, device: torch.device, dtype: torch.dtype, *,
        skip: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        state = {}
        for name, template in module.state_dict().items():
            if name in skip:
                continue
            key = prefix + _SOURCE_NAMES.get(name, name)
            value = self.read(key, template.shape)
            target_dtype = dtype if torch.is_floating_point(value) else value.dtype
            if name.startswith(("attn_hc.", "ffn_hc.", "mlp.gate.")) or name in {
                "self_attn.sinks", "hc_fn", "hc_base", "hc_scale",
            }:
                target_dtype = torch.float32
            if value.dtype == _FP8:
                scale = self.read(key + "_scale_inv")
                value = dequant_fp8_block_single(value, scale, target_dtype)
            state[name] = value.to(device=device, dtype=target_dtype)
        module.load_state_dict(state, strict=False, assign=True)

    def expert_bank(
        self, key: str, expected: Tensor, device: torch.device, fnuz: bool,
    ) -> tuple[Tensor, Tensor | None]:
        weights = self.read(key, expected.shape)
        if weights.dtype != _FP8:
            return weights.to(device), None
        e, n, k = expected.shape
        scale_shape = torch.Size((e, (n + 127) // 128, (k + 127) // 128))
        scales = self.read(key + "_scale_inv", scale_shape)
        if not fnuz:
            return weights.to(device), scales.to(device=device, dtype=torch.float32)
        converted = torch.empty_like(weights, dtype=torch.float8_e4m3fnuz, device=device)
        converted_scales = torch.empty_like(scales, dtype=torch.float32, device=device)
        # Bound host temporaries during conversion of the multi-gigabyte banks.
        for start in range(0, e, 16):
            part = slice(start, start + 16)
            w, s = to_e4m3fnuz(weights[part], scales[part])
            converted[part].copy_(w)
            converted_scales[part].copy_(s)
        return converted, converted_scales


def _map_embedding(path: Path, key: str, shape: torch.Size):
    # Validate the public safetensors metadata, then map the bytes ourselves so
    # no backend-specific get_tensor implementation can materialize the table.
    with safe_open(path, framework="pt") as shard:
        entry = shard.get_slice(key)
        code = entry.get_dtype()
        if tuple(entry.get_shape()) != tuple(shape):
            raise ValueError(f"Invalid Engram table shape for {key}")
    dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[code]
    with path.open("rb") as file:
        header_size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(header_size))
    offset = 8 + header_size + header[key]["data_offsets"][0]
    mapped = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=tuple(shape))
    return mapped, code == "BF16"


def _load_lookup(shards: _Shards, memory: HYV4FlashEngramLayer, prefix: str):
    table = memory.multi_head_embedding.embedding
    key = prefix + _TABLE
    memory.multi_head_embedding.mapped_weight = _map_embedding(shards.path(key), key, table.weight.shape)
    memory.lookup_table = shards.read(prefix + "lookup_table", memory.lookup_table.shape)
    memory.head_vocab_sizes = torch.tensor(memory.config_head_vocab_sizes, device="cpu")
    memory.multi_head_embedding.offsets = memory.multi_head_embedding.head_offsets()
    memory.hash_multipliers = memory.draw_hash_multipliers(int(memory.lookup_table.max()) + 1)


def load_hy4(
    path: Path, *, device: torch.device, dtype: torch.dtype, core_start: int,
    phase: str, fp8_fnuz: bool = False,
) -> Hy4Backend:
    """Load only the text components needed for cache, cached train, or online use."""
    if phase not in {"cache", "train", "online"}:
        raise ValueError(f"Unknown Hy4 load phase: {phase}")
    config = Hy4Config.from_local(path)
    shards = _Shards(path)
    # Initialize small RoPE buffers normally. All checkpoint-backed weights start on meta.
    with torch.device("meta"):
        backend = Hy4Backend(config, init_weights=False)
    backend.rotary_emb = type(backend.rotary_emb)(config, device=device).to(device)
    if phase != "train":
        shards.module(backend.embed_tokens, "model.embed_tokens.", device, dtype)
    if phase != "cache":
        shards.module(backend.hc_head, "model.hc_head.", device, dtype)
        shards.module(backend.norm, "model.norm.", device, dtype)
        head_dtype = torch.float32 if config.enable_lm_head_fp32 else dtype
        shards.module(backend.lm_head, "lm_head.", device, head_dtype)

    for i, layer in enumerate(backend.layers):
        prefix = f"model.layers.{i}."
        run_layer = phase == "online" or (i < core_start if phase == "cache" else i >= core_start)
        memory = layer.engram_layer
        if memory is not None and phase != "train":
            _load_lookup(shards, memory, prefix + "engram_layer.")
        if run_layer:
            skip = {"engram_layer." + name for name in (_TABLE, "lookup_table")}
            experts = getattr(layer.mlp, "experts", None)
            if experts is not None:
                expert_prefix = prefix + "mlp.experts."
                gu, gu_scale = shards.expert_bank(
                    expert_prefix + "gate_up_proj", experts.gate_up_proj, device, fp8_fnuz,
                )
                dn, dn_scale = shards.expert_bank(
                    expert_prefix + "down_proj", experts.down_proj, device, fp8_fnuz,
                )
                if (gu_scale is None) != (dn_scale is None):
                    raise ValueError("Inconsistent Hy4 expert bank weight formats")
                skip.update(("mlp.experts.gate_up_proj", "mlp.experts.down_proj"))
            shards.module(layer, prefix, device, dtype, skip=skip)
            if experts is not None and gu_scale is not None:
                layer.mlp.experts = FP8Experts(gu, gu_scale, dn, dn_scale, config.swiglu_limit)
            elif experts is not None:
                experts.gate_up_proj = nn.Parameter(gu.to(dtype), requires_grad=False)
                experts.down_proj = nn.Parameter(dn.to(dtype), requires_grad=False)
        elif phase == "cache" and i == core_start and memory is not None:
            shards.module(memory, prefix + "engram_layer.", device, dtype, skip={_TABLE, "lookup_table"})
        elif phase == "train":
            backend.layers[i] = nn.Identity()
    return backend.requires_grad_(False).eval()
