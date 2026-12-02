"""Hy4's four-stream text backend and anchor-only Engram boundary."""

from dataclasses import dataclass, replace
from math import log

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .hy4_config import Hy4Config
from .hy4_layers import (
    HYV4FlashDecoderLayer,
    HYV4FlashEngramLayer,
    HYV4FlashExperts,
    HYV4FlashHyperConnection,
    HYV4FlashHyperHead,
    HYV4FlashRMSNorm,
    HYV4FlashRotaryEmbedding,
)
from .model import DecoderBackend


LORA_MODULES = {
    "self_attn.linear_gate": "self_attn.gate_proj",
    "mlp.gate": "mlp.gate.projection",
    "mlp.routed_expert_down_proj": "mlp.pre_expert_proj",
    "mlp.routed_expert_up_proj": "mlp.post_expert_proj",
}


@dataclass
class Hy4Context:
    masks: dict[str, Tensor]
    rotary: dict[str, tuple[Tensor, Tensor]]
    engram_mask: Tensor
    lookups: dict[int, Tensor]


class Hy4Backend(DecoderBackend):
    arch = "hyv4flash"
    engram_rule = "anchor"

    def __init__(self, config: Hy4Config, *, init_weights: bool = True):
        super().__init__()
        self.config = config
        self.hc_mult = config.hc_mult
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.decoder_layers = nn.ModuleList(
            HYV4FlashDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.rotary_emb = HYV4FlashRotaryEmbedding(config)
        self.hc_head = HYV4FlashHyperHead(config)
        self.norm = HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if init_weights:
            self.apply(self._init_weights)

    @torch.no_grad()
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.normal_(std=std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.zero_()
        elif isinstance(module, HYV4FlashExperts):
            module.gate_up_proj.normal_(std=std)
            module.down_proj.normal_(std=std)
        elif isinstance(module, HYV4FlashHyperConnection):
            module.fn.normal_(std=std)
            module.base.zero_()
            module.base[:self.hc_mult].fill_(-log(max(self.hc_mult - 1, 1)))
            module.scale.fill_(0.01)
        elif isinstance(module, HYV4FlashHyperHead):
            module.hc_fn.normal_(std=std)
            module.hc_base.fill_(-log(max(self.hc_mult - 1, 1)))
            module.hc_scale.fill_(0.01)
        elif isinstance(module, HYV4FlashEngramLayer):
            module.unified_pre_gamma.fill_(1)
            for scale in module.unified_per_hc_scales.parameters():
                scale.normal_(std=std)

    @property
    def layers(self):
        return self.decoder_layers

    @property
    def adapter_device(self):
        return self.lm_head.weight.device

    def validate_loop(self, core_start: int, core_end: int):
        if any(core_start < i - 1 < core_end for i in self.config.engram_layer_ids or []):
            raise ValueError("Engram layers may be at the anchor or outside the Hy4 loop core")
        if self.config.mlp_layer_types[0] == "dense" and core_start == 0:
            raise ValueError("The Hy4 dense layer 0 is excluded from adapter targets")

    def _context(
        self, ids: Tensor, attention_mask: Tensor | None, hidden: Tensor, lookups: dict[int, Tensor],
    ) -> Hy4Context:
        length = ids.shape[1]
        limit = min(self.config.index_topk, self.config.max_position_embeddings, 2048)
        if length > limit:
            raise ValueError(f"Hy4's dense pilot path accepts at most {limit} tokens")
        positions = torch.arange(length, device=ids.device)
        distance = positions[:, None] - positions
        valid = (distance >= 0)[None, None]
        active = ids != self.config.engram_pad_id
        if attention_mask is not None:
            if ids.shape != attention_mask.shape:
                raise ValueError("Hy4 attention mask must be token-aligned")
            valid = valid & attention_mask[:, None, None, :].bool()
            active = active & attention_mask.bool()
        masks, rotary = {}, {}
        position_ids = positions.view(1, 1, -1).expand(3, ids.shape[0], -1)
        for name in self.rotary_emb.layer_types:
            allowed = valid if name == "indexed_attention" else valid & (distance < self.config.sliding_window)
            masks[name] = torch.zeros_like(allowed, dtype=hidden.dtype).masked_fill(
                ~allowed, torch.finfo(hidden.dtype).min,
            )
            rotary[name] = self.rotary_emb(hidden, position_ids, name)
        return Hy4Context(masks, rotary, active, lookups)

    def embed(self, ids: Tensor, attention_mask: Tensor | None):
        if ids.shape[1] > min(self.config.index_topk, self.config.max_position_embeddings, 2048):
            raise ValueError("Hy4 dense attention input exceeds the context limit")
        embedded = self.embed_tokens(ids)
        hidden = embedded.repeat(1, 1, self.hc_mult)
        lookups = {}
        if self.config.engram_layer_ids:
            pad_id = self.config.engram_pad_id
            ngram_ids = ids if attention_mask is None else ids.masked_fill(~attention_mask.bool(), pad_id)
            ngrams = torch.stack([
                F.pad(ngram_ids, (offset, 0), value=pad_id)[:, :ids.shape[1]]
                for offset in range(self.config.engram_max_ngram_size)
            ], dim=-1)
            for layer_id in self.config.engram_layer_ids:
                i = layer_id - 1
                lookups[i] = self.layers[i].engram_layer.lookup(ngrams)
        return hidden, self._context(ids, attention_mask, hidden, lookups)

    def _apply_engram(self, index: int, hidden: Tensor, context: Hy4Context) -> Tensor:
        lookup = context.lookups.get(index)
        if lookup is None:
            return hidden
        return hidden + self.layers[index].engram_layer(hidden, lookup, context.engram_mask)

    def prelude(self, ids: Tensor, attention_mask: Tensor | None, end: int):
        hidden, context = super().prelude(ids, attention_mask, end)
        streams = hidden.unflatten(-1, (self.hc_mult, self.hidden_size))
        anchor = self._apply_engram(end, streams, context).flatten(-2)
        # The boundary Engram is part of the anchor, so no core pass applies it again.
        return anchor, replace(context, lookups={i: t for i, t in context.lookups.items() if i > end})

    def cache_lookups(self, context: Hy4Context) -> dict[int, Tensor]:
        return context.lookups

    def resume_prelude(
        self, ids: Tensor, anchor: Tensor, lookups: dict[int, Tensor], core_start: int,
    ) -> tuple[Tensor, Hy4Context]:
        if anchor.shape != (*ids.shape, self.hidden_size * self.hc_mult):
            raise ValueError("Invalid Hy4 cached anchor shape")
        expected = {i - 1 for i in self.config.engram_layer_ids or [] if i - 1 > core_start}
        width = (self.config.engram_max_ngram_size - 1) * self.config.engram_n_embed_per_ngram
        if expected != lookups.keys() or any(row.shape != (*ids.shape, width) for row in lookups.values()):
            raise ValueError("Invalid Hy4 cached coda Engram lookups")
        return anchor, self._context(ids, None, anchor, lookups)

    def run_layer(self, index: int, hidden: Tensor, context: Hy4Context, pass_index: int):
        layer = self.layers[index]
        streams = self._apply_engram(index, hidden.unflatten(-1, (self.hc_mult, self.hidden_size)), context)
        return layer(
            streams, context.masks[layer.attention_type], context.rotary[layer.attention_type],
        ).flatten(-2)

    def final_hidden(self, hidden: Tensor):
        return self.norm(self.hc_head(hidden.unflatten(-1, (self.hc_mult, self.hidden_size))))

    def head(self, hidden: Tensor):
        normalized = self.final_hidden(hidden)
        if self.config.enable_lm_head_fp32:
            return F.linear(normalized.float(), self.lm_head.weight.float())
        return self.lm_head(normalized)

    def lora_targets(self, index: int):
        attention = (
            "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
            "self_attn.linear_gate", "self_attn.o_proj",
        )
        if self.config.mlp_layer_types[index] == "dense":
            return attention if index > 0 else ()
        return attention + (
            "mlp.gate", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
            "mlp.shared_experts.down_proj", "mlp.routed_expert_down_proj", "mlp.routed_expert_up_proj",
        )

    def lora_module_path(self, export_path: str):
        return LORA_MODULES.get(export_path, export_path)
