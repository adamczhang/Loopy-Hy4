"""Map the m350 RAD text trunk into the existing Hy4 backend."""

from dataclasses import fields
from functools import partial
from pathlib import Path

import torch
from torch import nn

from .hy4 import Hy4Backend
from .hy4_config import Hy4Config
from .rad import RadFile, project_verification_dir
from .rad_weights import RadExperts, RadWeightProvider


_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "post_self_attn_layernorm.weight": "attn_post_norm.weight",
    "post_mlp_layernorm.weight": "ffn_post_norm.weight",
    "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a.weight",
    "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "self_attn.kv_b_proj.weight": "attn_kv_b.weight",
    "self_attn.sinks": "attn_sinks.weight",
    "mlp.combine_output_norm.weight": "ffn_post_norm.weight",
    "mlp.gate.projection.weight": "glm_router.weight",
    "mlp.gate.e_score_correction_bias": "glm_router.correction",
    **{f"{part}.{key}": f"{source}.{key}"
       for part, source in (("attn_hc", "hc_attn"), ("ffn_hc", "hc_ffn"))
       for key in ("fn", "base", "scale")},
}
_ENGRAM = {
    "value_proj.weight": "engram_value.weight",
    "value_proj.bias": "engram_value.bias",
    "unified_pre_gamma": "engram_value_gain.weight",
}
_ENGRAM_JOINED = {
    "lookup_per_head_norms": "engram_head_norm",
    "key_projs": "engram_key",
    "norm_key": "engram_key_norm",
    "norm_query": "engram_query_norm",
    "unified_per_hc_scales": "engram_branch_scale",
}


def _config(rad: RadFile) -> Hy4Config:
    if rad.arch != "hyv4flash" or rad.metadata.get("model_type") != "hy_v4_flash":
        raise ValueError("Expected a hyv4flash RAD container with hy_v4_flash metadata")
    text = {key.removeprefix("text_config."): value for key, value in rad.metadata.items()
            if key.startswith("text_config.")}
    Hy4Config.validate_text_config(text)
    scalar = {bool: lambda value: bool(int(value)), int: int, float: float, str: str}
    values = {field.name: scalar[field.type](text[field.name]) for field in fields(Hy4Config)
              if field.name in text and field.type in scalar}
    for key in ("layer_types", "mlp_layer_types"):
        values[key] = text[key].split()
    ids = [int(value) for value in str(text.get("engram_layer_ids", "")).split()]
    heads = values.get("engram_n_head_per_ngram", 8)
    sizes = {}
    for i in ids:
        flat = [int(value) for value in text[f"engram_layer_head_vocab_sizes.{i}"].split()]
        sizes[str(i)] = [flat[start:start + heads] for start in range(0, len(flat), heads)]
    map_sizes = {rad.tensors[f"blk.{i - 1}.engram_token_map"].shape[0] for i in ids}
    if len(map_sizes) > 1:
        raise ValueError("Hy4 RAD Engram token maps have inconsistent sizes")
    rope = {}
    for name in set(values["layer_types"]):
        prefix = f"rope_parameters.{name}."
        rope[name] = {
            "rope_theta": float(text[prefix + "rope_theta"]),
            "rope_type": text[prefix + "rope_type"],
            "mrope_section": [int(value) for value in text[prefix + "mrope_section"].split()],
        }
    values.update(engram_layer_ids=ids, engram_layer_head_vocab_sizes=sizes, rope_parameters=rope)
    if map_sizes:
        values["engram_lookup_table_size"] = map_sizes.pop()
    return Hy4Config(**values)


def _read_state(weights: RadWeightProvider, module: nn.Module, prefix: str, mapping: dict[str, str],
                *, skip=(), float32=()) -> None:
    state = {}
    for key, template in module.state_dict().items():
        if key in skip:
            continue
        name = mapping[key]
        entry = weights.entry(prefix + name, template.shape)
        dtype = torch.float32 if key in float32 else weights.dtype
        state[key] = weights.read(entry, device=weights.device, dtype=dtype)
    module.load_state_dict(state, strict=False, assign=True)


def _load_engram_lookup(weights: RadWeightProvider, memory, prefix: str) -> None:
    table = memory.multi_head_embedding
    entry = weights.entry(prefix + "engram_table.weight", table.embedding.weight.shape)
    table.read_rows = partial(weights.engram, entry)
    for attribute, name, shape, dtype in (
        ("lookup_table", "engram_token_map", memory.lookup_table.shape, torch.int32),
        ("hash_multipliers", "engram_mult", (memory.max_ngram_size,), torch.int64),
        ("head_vocab_sizes", "engram_vocab_sizes", (memory.num_hash_heads,), torch.int64),
    ):
        entry = weights.entry(prefix + name, shape)
        setattr(memory, attribute, weights.read(entry, device=torch.device("cpu"), dtype=dtype))
    offsets = weights.entry(prefix + "engram_offsets", (memory.num_hash_heads,))
    table.offsets = weights.read(offsets, device=torch.device("cpu"), dtype=torch.int64)
    if memory.head_vocab_sizes.tolist() != memory.config_head_vocab_sizes or not torch.equal(
        table.offsets, table.head_offsets(),
    ):
        raise ValueError(f"RAD Engram head sizes or offsets disagree for {prefix}")


def _load_engram_projections(weights: RadWeightProvider, memory, prefix: str) -> None:
    skip = {"multi_head_embedding.embedding.weight", "lookup_table"}
    state = {}
    joined = {}
    for key, template in memory.state_dict().items():
        if key in skip:
            continue
        if key in _ENGRAM:
            entry = weights.entry(prefix + _ENGRAM[key], template.shape)
            value = weights.read(entry, device=weights.device, dtype=weights.dtype)
        else:
            module, index, *suffix = key.split(".")
            role = _ENGRAM_JOINED[module] + "." + (suffix[0] if suffix else "weight")
            count = memory.num_hash_heads if module == "lookup_per_head_norms" else memory.hc_mult
            if role not in joined:
                shape = (count * template.shape[0], *template.shape[1:])
                entry = weights.entry(prefix + role, shape)
                joined[role] = weights.read(entry, device=weights.device, dtype=weights.dtype)
            value = joined[role].view(count, *template.shape)[int(index)]
        state[key] = value
    memory.load_state_dict(state, strict=False, assign=True)
    for norm in memory.lookup_per_head_norms:
        norm.eps = torch.finfo(torch.float32).eps
    for norm in (*memory.norm_query, *memory.norm_key, memory.unified_rmsnorm):
        norm.eps = torch.finfo(torch.float32).eps


def _join_queries(weights: RadWeightProvider, nope, rope, heads: int) -> torch.Tensor:
    """Reverse the head-major RAD_MAP_ROWS split of q_b."""
    left = weights.read(nope, device=weights.device, dtype=weights.dtype).reshape(heads, -1, nope.shape[-1])
    right = weights.read(rope, device=weights.device, dtype=weights.dtype).reshape(heads, -1, rope.shape[-1])
    return torch.cat((left, right), dim=1).flatten(0, 1)


def _load_layer(weights: RadWeightProvider, layer, prefix: str) -> None:
    attention = layer.self_attn
    q_b = attention.q_b_proj
    heads, cols = attention.num_heads, q_b.in_features
    nope = weights.entry(prefix + "attn_q_nope.weight", (heads * attention.qk_nope_head_dim, cols))
    rope = weights.entry(prefix + "attn_q_rope.weight", (heads * attention.qk_rope_head_dim, cols))
    q_b.weight = nn.Parameter(_join_queries(weights, nope, rope, heads), requires_grad=False)
    loaded = {"self_attn.q_b_proj.weight"}

    projections = {
        "self_attn.q_a_proj": "attn_q_a",
        "self_attn.gate_proj": "attn_gate",
        "self_attn.o_proj": "attn_output",
    }
    mlp = layer.mlp
    if hasattr(mlp, "experts"):
        mlp.experts = RadExperts(weights, prefix, mlp.experts)
        projections.update({
            "mlp.pre_expert_proj": "ffn_latent_in", "mlp.post_expert_proj": "ffn_latent_out",
            "mlp.shared_experts.down_proj": "ffn_down_shexp",
        })
        mlp, fused = mlp.shared_experts, "ffn_gate_up_shexp"
    else:
        projections["mlp.down_proj"] = "ffn_down"
        fused = "ffn_gate_up"
    for key, source in projections.items():
        linear = layer.get_submodule(key)
        entry = weights.entry(prefix + source + ".weight", linear.weight.shape)
        value = weights.read(entry, device=weights.device, dtype=weights.dtype)
        linear.weight = nn.Parameter(value, requires_grad=False)
        loaded.add(key + ".weight")
    gate, up = mlp.gate_proj, mlp.up_proj
    split = gate.out_features
    entry = weights.entry(prefix + fused + ".weight", (split + up.out_features, gate.in_features))
    value = weights.read(entry, device=weights.device, dtype=weights.dtype)
    gate.weight = nn.Parameter(value[:split], requires_grad=False)
    up.weight = nn.Parameter(value[split:], requires_grad=False)
    mlp_key = "mlp" if mlp is layer.mlp else "mlp.shared_experts"
    loaded.update((mlp_key + ".gate_proj.weight", mlp_key + ".up_proj.weight"))

    skip = loaded | {key for key in layer.state_dict() if key.startswith("engram_layer.")}
    float32 = {key for key in _LAYER if key.startswith(("attn_hc.", "ffn_hc.", "mlp.gate."))}
    _read_state(weights, layer, prefix, _LAYER, skip=skip, float32=float32 | {"self_attn.sinks"})
    if layer.engram_layer is not None:
        _load_engram_projections(weights, layer.engram_layer, prefix)


_PHASES = ("cache", "train", "online", "parity")


def _loads_layer_at_build(phase: str, i: int, core_start: int) -> bool:
    """Which decoder layers `_build_backend` loads (and so registers expert banks for) up front.

    `parity` loads none: the layer-wise harness loads, runs and releases one layer at a time.
    """
    if phase not in _PHASES:
        raise ValueError(f"Unknown Hy4 load phase: {phase}")
    if phase == "parity":
        return False
    return phase == "online" or (i < core_start if phase == "cache" else i >= core_start)


def _build_backend(weights: RadWeightProvider, core_start: int, phase: str, *, layer_stop: int | None = None) -> Hy4Backend:
    if phase not in _PHASES:
        raise ValueError(f"Unknown Hy4 load phase: {phase}")
    config = _config(weights.rad)
    with torch.device("meta"):
        backend = Hy4Backend(config, init_weights=False)
    backend.rotary_emb = type(backend.rotary_emb)(config, device=weights.device).to(weights.device)
    if phase != "train":
        _read_state(weights, backend.embed_tokens, "", {"weight": "token_embd.weight"})
    if phase != "cache":
        _read_state(weights, backend.hc_head, "", {f"hc_{key}": f"hc_head.{key}"
                    for key in ("fn", "base", "scale")}, float32=("hc_fn", "hc_base", "hc_scale"))
        _read_state(weights, backend.norm, "", {"weight": "output_norm.weight"})
        _read_state(weights, backend.lm_head, "", {"weight": "output.weight"},
                    float32=("weight",) if config.enable_lm_head_fp32 else ())

    if layer_stop is not None:
        if phase != "train" or not core_start < layer_stop <= config.num_hidden_layers:
            raise ValueError("A RAD layer stop requires a nonempty training subset")
        del backend.decoder_layers[layer_stop:]

    for i, layer in enumerate(backend.layers):
        prefix = f"blk.{i}."
        memory = layer.engram_layer
        if memory is not None:
            # Both the live gather and cached rows already carry the stored E4M3 quantization.
            memory.fp8_embedding = False
            if phase != "train":
                _load_engram_lookup(weights, memory, prefix)
        if _loads_layer_at_build(phase, i, core_start):
            _load_layer(weights, layer, prefix)
        elif phase == "cache" and i == core_start and memory is not None:
            _load_engram_projections(weights, memory, prefix)
        elif phase == "train":
            backend.layers[i] = nn.Identity()
    return backend.requires_grad_(False).eval()


def open_hy4_rad_weights(
    path: Path, *, device: torch.device, dtype: torch.dtype,
    expected_sha256: str, revision: str, force_recheck: bool = False, expert_decode: str = "cpu",
    expert_stage_bytes: int | None = None,
) -> RadWeightProvider:
    rad = RadFile(
        path, expected_sha256=expected_sha256, revision=revision,
        verification_dir=project_verification_dir(), force_recheck=force_recheck,
    )
    try:
        return RadWeightProvider(rad, device, dtype, expert_decode=expert_decode,
                                 expert_stage_bytes=expert_stage_bytes)
    except BaseException:
        rad.close()
        raise


def load_hy4_rad(
    path: Path, *, device: torch.device, dtype: torch.dtype, core_start: int, phase: str,
    expected_sha256: str, revision: str, force_recheck: bool = False, expert_decode: str = "cpu",
    layer_stop: int | None = None, expert_stage_bytes: int | None = None,
) -> Hy4Backend:
    """Load text components from the content-pinned RAD used by both student and teacher."""
    if phase not in {"cache", "train", "online"}:
        raise ValueError(f"Unknown Hy4 load phase: {phase}")
    weights = open_hy4_rad_weights(
        path, device=device, dtype=dtype, expected_sha256=expected_sha256, revision=revision,
        force_recheck=force_recheck, expert_decode=expert_decode, expert_stage_bytes=expert_stage_bytes,
    )
    try:
        return _build_backend(weights, core_start, phase, layer_stop=layer_stop)
    except BaseException:
        weights.rad.close()
        raise
