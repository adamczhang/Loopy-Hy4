"""The text, dense-context subset of the Hy4-flash configuration."""

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass
class Hy4Config:
    vocab_size: int = 120832
    hidden_size: int = 3072
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    swa_num_attention_heads: int = 64
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    learnable_sink_init: float = 0.0
    max_position_embeddings: int = 1048576
    index_topk: int = 2048
    sliding_window: int = 512
    layer_types: list[str] | None = None
    rope_parameters: dict | None = None
    hidden_act: str = "silu"
    intermediate_size: int = 13824
    mlp_layer_types: list[str] | None = None
    routed_expert_hidden_size: int = 1536
    moe_intermediate_size: int = 1536
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    initializer_range: float = 0.006
    rms_norm_eps: float = 1e-5
    pad_token_id: int = 120002
    engram_pad_id: int = 120002
    engram_layer_ids: list[int] | None = None
    engram_layer_head_vocab_sizes: dict | None = None
    engram_lookup_table_size: int = 120818
    engram_max_ngram_size: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    engram_fp8_embedding: bool = False
    engram_seed: int = 0
    enable_lm_head_fp32: bool = True

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "indexed_attention" if i < 2 or i % 4 == 1 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        self.layer_types = [self._layer_type(name) for name in self.layer_types]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "indexed_attention", "sliding_attention",
        }:
            raise ValueError("Invalid Hy4 attention layer types")
        if len(self.mlp_layer_types) != self.num_hidden_layers or set(self.mlp_layer_types) - {"dense", "sparse"}:
            raise ValueError("Invalid Hy4 MLP layer types")
        defaults = {
            "indexed_attention": {"rope_type": "default", "rope_theta": 1e7, "mrope_section": [12, 10, 10]},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [12, 10, 10]},
        }
        for name, params in (self.rope_parameters or {}).items():
            defaults[self._layer_type(name)].update(params)
        self.rope_parameters = defaults
        for name in set(self.layer_types):
            rope = self.rope_parameters[name]
            if rope["rope_type"] != "default" or sum(rope["mrope_section"]) != self.head_dim // 2:
                raise ValueError(f"Unsupported Hy4 RoPE parameters for {name}")
        if self.engram_layer_ids:
            if not 0 <= self.engram_pad_id < self.engram_lookup_table_size:
                raise ValueError("Engram pad ID must fit the lookup table")
            for i in self.engram_layer_ids:
                sizes = (self.engram_layer_head_vocab_sizes or {}).get(str(i), [])
                if (
                    not 1 <= i <= self.num_hidden_layers or len(sizes) != self.engram_max_ngram_size - 1
                    or any(len(order) != self.engram_n_head_per_ngram for order in sizes)
                ):
                    raise ValueError(f"Invalid Engram hash table configuration for layer {i}")

    @staticmethod
    def _layer_type(name: str) -> str:
        return "indexed_attention" if name == "deepseek_sparse_attention" else name

    @property
    def head_dim(self) -> int:
        return self.qk_rope_head_dim

    @property
    def num_key_value_heads(self) -> int:
        return self.num_attention_heads

    @property
    def num_local_experts(self) -> int:
        return self.n_routed_experts

    @property
    def moe_hidden_size(self) -> int:
        return self.routed_expert_hidden_size

    def attention_config(self, index: int):
        if self.layer_types[index] == "sliding_attention":
            return replace(self, num_attention_heads=self.swa_num_attention_heads)
        return self

    @staticmethod
    def validate_text_config(text: dict) -> None:
        for name in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
            if f"swa_{name}" in text and int(text[f"swa_{name}"]) != int(text[name]):
                raise ValueError(f"Unsupported Hy4 sliding-window dimension override: {name}")
        flags = ("enable_ihc", "gated_mla", "sandwich_norm", "moe_router_use_sigmoid")
        if any(not int(text.get(flag, True)) for flag in flags):
            raise ValueError("Expected iHC, gated MLA, sandwich norm and sigmoid routing")

    @classmethod
    def from_local(cls, path: Path):
        outer = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if outer["model_type"] != "hy_v4_flash":
            raise ValueError("Expected a hy_v4_flash checkpoint")
        text = outer["text_config"]
        quant = text.get("quantization_config")
        if quant is not None and (quant.get("fmt"), quant.get("weight_block_size")) != ("e4m3", [128, 128]):
            raise ValueError("Hy4 FP8 checkpoint must use OCP E4M3 with 128×128 blocks")
        cls.validate_text_config(text)
        kwargs = {field.name: text[field.name] for field in fields(cls) if field.name in text}
        return cls(**kwargs)
