# Copyright 2026 Tencent HunYuan Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapted from transformers PR #50903, commit 0522432a32b2e89b0020fe28e8ffed350992b561.

Text decoder components only, with dense indexed attention at the pilot length,
an injectable sink-aware attention callable, and separable Engram lookups.
"""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.activations import ACT2FN

from .hy4_config import Hy4Config as HYV4FlashConfig, Hy4Config as HYV4FlashTextConfig


class HYV4FlashRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        HYV4FlashRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class HYV4FlashRotaryEmbedding(nn.Module):
    def __init__(self, config: HYV4FlashTextConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.layer_types = list(set(config.layer_types))
        self.rope_type = {}
        self.mrope_section = {}
        for layer_type in self.layer_types:
            rope_params = self.config.rope_parameters[layer_type]
            if rope_params is None:
                continue

            self.rope_type[layer_type] = rope_params["rope_type"]
            self.mrope_section[layer_type] = rope_params.get("mrope_section", [24, 20, 20])
            curr_inv_freq, curr_attention_scaling = self.compute_default_rope_parameters(
                self.config, device, layer_type=layer_type,
            )
            setattr(self, f"{layer_type}_inv_freq", nn.Buffer(curr_inv_freq, persistent=False))
            setattr(self, f"{layer_type}_attention_scaling", curr_attention_scaling)

    @staticmethod
    def compute_default_rope_parameters(
        config: HYV4FlashTextConfig, device=None, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
            layer_type (`str`):
                The current layer type if the model has different RoPE parameters per type.
                Should not be used unless `config.layer_types is not None`

        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    def forward(self, x, position_ids, layer_type: str):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")

        # Key difference: `position_ids` is already 3D `[3, batch, seq]` and `cos`/`sin` stay in fp32
        # to match `apply_rotary_pos_emb`, which performs the rotation in fp32.
        freqs = position_ids[..., None].float() * inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * attention_scaling
        sin = freqs.sin() * attention_scaling

        cos = self.recomposition_frequencies(cos, layer_type)
        sin = self.recomposition_frequencies(sin, layer_type)
        return cos, sin

    def recomposition_frequencies(self, freq, layer_type):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        mrope_section = self.mrope_section[layer_type]
        freqs_thw = freq[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


class HYV4FlashMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class HYV4FlashExperts(nn.Module):
    """Routed experts, sized on the MoE latent width rather than on `hidden_size`."""

    def __init__(self, config: HYV4FlashTextConfig):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.moe_hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.swiglu_limit = config.swiglu_limit

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[expert_idx])
            current = self._apply_gate(F.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx]))
            current = F.linear(current, self.down_proj[expert_idx]) * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, current.to(final.dtype))
        return final

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(min=None, max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        # Simple swiglu instead of alpha
        return F.silu(gate) * up


class HYV4FlashTopkRouter(nn.Module):
    def __init__(self, config: HYV4FlashConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.projection = nn.Linear(self.hidden_dim, self.num_experts, bias=False, dtype=torch.float32)
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.e_score_correction_bias = nn.Buffer(torch.zeros((self.num_experts), dtype=torch.float32))

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        router_logits = self.projection(hidden_states.float())
        scores = router_logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias
        group_scores = (
            scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, self.num_experts // self.num_group)
            .reshape(-1, self.num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


class HYV4FlashMoE(nn.Module):
    """MoE block whose routed experts run in a latent space (`ℓ-MoE`).

    `pre_expert_proj` maps the hidden states into the latent width before the experts and
    `post_expert_proj` maps their combined output back. The router and the shared expert keep
    seeing the full-width input, and the sandwich norm closes the block.
    """

    def __init__(self, config: HYV4FlashTextConfig):
        super().__init__()
        self.config = config
        self.experts = HYV4FlashExperts(config)
        self.gate = HYV4FlashTopkRouter(config)
        self.shared_experts = HYV4FlashMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        self.pre_expert_proj = nn.Linear(config.hidden_size, config.moe_hidden_size, bias=False)
        self.post_expert_proj = nn.Linear(config.moe_hidden_size, config.hidden_size, bias=False)
        self.combine_output_norm = HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        # Key difference: project routed tokens into and out of the latent expert space (`moe_hidden_size`).
        routed_in = self.pre_expert_proj(hidden_states)
        routed_out = self.experts(routed_in, topk_indices, topk_weights)
        routed_out = self.post_expert_proj(routed_out)

        hidden_states = routed_out + self.shared_experts(hidden_states)
        return self.combine_output_norm(hidden_states).view(*orig_shape)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    # glm rope style (with full dim) and full precision
    original_dtype = q.dtype

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Interleave them instead of usual shape
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim=-1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim=-1)

    q_embed = (q.float() * cos) + (rotate_half(q).float() * sin)
    k_embed = (k.float() * cos) + (rotate_half(k).float() * sin)

    return q_embed.to(original_dtype), k_embed.to(original_dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float | int = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # Key difference from `eager_attention_forward`: optional attention sinks.
    if module.sinks is not None:
        sinks = module.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        attn_weights = torch.cat([attn_weights, sinks], dim=-1)

    # Subtract max for BF16/FP16 numerical stability
    attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
    probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)

    if module.sinks is not None:
        probs = probs[..., :-1]  # drop the sink

    attn_weights = nn.functional.dropout(probs, p=dropout, training=module.training).to(value_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class HYV4FlashAttention(nn.Module):
    """Gated MLA whose per-layer head dimensions come from `config.per_layer_config[layer_idx]`.

    `sliding_attention` layers attend to the last `config.sliding_window` keys with a wider head
    count; `indexed_attention` layers attend to the tokens `compressed_indexer` recalled. Both carry
    learned attention sinks.
    """

    def __init__(self, config: HYV4FlashTextConfig, layer_idx: int):
        super().__init__()
        model_config = config
        config = config.attention_config(layer_idx)
        self.config = model_config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads

        self.is_causal = True

        self.q_proj = (
            None
            if self.q_lora_rank is not None
            else nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        )
        self.q_a_proj = (
            nn.Linear(self.hidden_size, self.q_lora_rank, bias=config.attention_bias)
            if self.q_lora_rank is not None
            else None
        )
        self.q_a_layernorm = HYV4FlashRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = (
            nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
            if self.q_lora_rank is not None
            else None
        )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = HYV4FlashRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = self.qk_head_dim ** (-0.5)
        self.attention_type = model_config.layer_types[layer_idx]
        self.gate_projection_size = self.v_head_dim
        self.gate_proj = nn.Linear(config.hidden_size, self.num_heads * self.gate_projection_size, bias=False)
        self.sinks = nn.Parameter(torch.full((self.num_heads,), config.learnable_sink_init, dtype=torch.float32))
        self.attention_impl: Callable = eager_attention_forward

    def expand_kv(self, kv_nope: torch.Tensor, k_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Expands the compressed latents into key and value states. Args:
            - kv_nope: key + value without positional encoding, shape [batch_size, 1, seqlen, self.kv_lora_rank]
            - k_rot: shared key with positional encoding, shape [batch_size, 1, seqlen, self.qk_rope_head_dim]
        Returns the key and value states, two tensors of shape [batch, num_heads, seq, (k or v)_head_dim].
        """
        batch_size, _, seq_length, _ = kv_nope.shape
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage

        # Concatenate k_nope and k_rot in a new tensor
        key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        return key_states, value_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

        gate_states = self.gate_proj(hidden_states).view(batch_size, seq_length, -1, self.gate_projection_size)

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(k_pass, k_rot)

        attn_output, attn_weights = self.attention_impl(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )

        attn_output = attn_output * torch.sigmoid(gate_states)
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class HYV4FlashEngramEmbedding(nn.Module):
    """Hash-head embedding table with a distinct prime vocabulary per head.

    The heads share one flat `nn.Embedding` and are told apart by an offset, which keeps a single
    contiguous table instead of a `ModuleList` of differently sized ones. A negative hash id marks a
    position that owns no n-gram and reads back as zeros.
    """

    def __init__(self, head_vocab_sizes: list[int], embedding_dim: int):
        super().__init__()
        self.head_vocab_sizes = head_vocab_sizes
        self.offsets = nn.Buffer(self.head_offsets(), persistent=False)
        self.embedding = nn.Embedding(sum(head_vocab_sizes), embedding_dim)
        self.mapped_weight = None
        self.read_rows = None

    def head_offsets(self) -> torch.Tensor:
        """Row at which each head's slice of the shared table starts."""
        return torch.tensor([0] + self.head_vocab_sizes[:-1]).cumsum(0)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        # Explicit device placement mirrors `Qwen4ExpTextNGramEmbedding`: `_no_placement_params` may leave
        # the ~32 GB table on CPU when GPUs cannot fit it, so only the looked-up rows cross to the device.
        if self.read_rows is not None:
            indices = hash_ids.cpu().clamp_min(0) + self.offsets
            embeddings = self.read_rows(indices)
        elif self.mapped_weight is None:
            indices = hash_ids.to(self.embedding.weight.device).clamp_min(0) + self.offsets
            embeddings = self.embedding(indices)
        else:
            mapped, bf16 = self.mapped_weight
            indices = hash_ids.cpu().clamp_min(0) + self.offsets
            # Advanced indexing copies only the selected embedding rows.
            embeddings = torch.from_numpy(mapped[indices.numpy()])
            if bf16:
                embeddings = embeddings.view(torch.bfloat16)
        embeddings = embeddings.to(hash_ids.device)
        return embeddings.masked_fill(hash_ids.unsqueeze(-1) < 0, 0.0)


class HYV4FlashEngramBranchScales(nn.Module):
    """Per-hyper-connection branch scales; kept as a callable module so accelerate offload hooks materialize them."""

    def __init__(self, hc_mult: int, hidden_size: int):
        super().__init__()
        for i in range(hc_mult):
            self.register_parameter(str(i), nn.Parameter(torch.empty(hidden_size)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.stack([scale * hidden_states for scale in self.parameters()], dim=2)


def _fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Quantize to fp8 (e4m3) per vector and back, as Engram embeddings were trained to be read.

    Published checkpoints store the Engram table in bf16 with no `quantization_config` or per-tensor
    `weight_scale`, so `FineGrainedFP8Config` (`modules_to_convert` / `FP8Embedding`) does not apply.
    """
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (quantized - x).detach()


class HYV4FlashEngramLayer(nn.Module):
    """Engram memory: a hashed n-gram lookup added to the hidden streams before attention.

    Each n-gram order from 2 to `engram_max_ngram_size` is mixed into `engram_n_head_per_ngram` hash
    ids, which index this layer's embedding table. The looked-up vectors are normalized per head,
    concatenated and projected once into a shared value, then gated per hyper-connection channel by
    how well that channel's query matches the memory's key.
    """

    def __init__(self, config: HYV4FlashTextConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_head_per_ngram = config.engram_n_head_per_ngram
        self.fp8_embedding = config.engram_fp8_embedding
        self.pad_id = config.engram_pad_id
        self.seed = config.engram_seed

        # One table for all heads, laid out n-gram-major: the order `hash_ngrams` produces the hash ids in.
        head_vocab_sizes = [size for order in config.engram_layer_head_vocab_sizes[str(layer_id)] for size in order]
        self.config_head_vocab_sizes = head_vocab_sizes
        self.num_hash_heads = len(head_vocab_sizes)
        head_dim = config.engram_n_embed_per_ngram // self.n_head_per_ngram
        engram_size = (self.max_ngram_size - 1) * config.engram_n_embed_per_ngram

        self.head_vocab_sizes = nn.Buffer(torch.tensor(head_vocab_sizes), persistent=False)
        # Engram hashes a normalized vocabulary in which tokens that only differ by case, accent or
        # whitespace share an id. The map is frozen with the checkpoint rather than rebuilt from the
        # tokenizer, so the hashes stay the ones the memory was trained on.
        self.lookup_table = nn.Buffer(torch.arange(config.engram_lookup_table_size, dtype=torch.int32))
        # The multipliers define the hash, so the trained memory is only readable with the values it was built
        # with. The checkpoint keeps the seed they were drawn from; the draw is bounded by the size of the
        # compressed vocabulary, which for the identity map above is its length. `_init_weights` draws them
        # again from the map the checkpoint loads.
        self.hash_multipliers = nn.Buffer(
            self.draw_hash_multipliers(config.engram_lookup_table_size), persistent=False
        )

        self.multi_head_embedding = HYV4FlashEngramEmbedding(head_vocab_sizes, head_dim)
        self.lookup_per_head_norms = nn.ModuleList([nn.RMSNorm(head_dim) for _ in range(self.num_hash_heads)])
        self.value_proj = nn.Linear(engram_size, self.hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(engram_size, self.hidden_size) for _ in range(self.hc_mult)])
        self.norm_key = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)])
        self.norm_query = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)])
        self.unified_rmsnorm = nn.RMSNorm(self.hidden_size, elementwise_affine=False)
        self.unified_pre_gamma = nn.Parameter(torch.empty(self.hidden_size))
        self.unified_per_hc_scales = HYV4FlashEngramBranchScales(self.hc_mult, self.hidden_size)

    def draw_hash_multipliers(self, compressed_vocab_size: int) -> torch.Tensor:
        """Draw the odd multipliers an n-gram is mixed with, as the memory was built: NumPy's default generator
        seeded per layer, bounded so that a product with any compressed id stays within int64."""
        half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
        generator = np.random.default_rng(self.seed + 10007 * self.layer_id)
        drawn = generator.integers(0, half_bound, size=self.max_ngram_size, dtype=np.int64)
        return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)

    def hash_ngrams(self, ngram_tokens: torch.Tensor) -> torch.Tensor:
        """Mix `[batch, tokens, max_ngram_size]` shifted token ids into one hash id per head."""
        # The map covers the tokenizer's ids; the embedding pads past them and resizing adds more. Those ids
        # have no normalized form and read as padding.
        table_size = self.lookup_table.shape[0]
        compressed = self.lookup_table[ngram_tokens.clamp_max(table_size - 1)]
        compressed = torch.where(ngram_tokens < table_size, compressed, self.lookup_table[self.pad_id])
        mixed = compressed.long() * self.hash_multipliers
        hash_ids = []
        for ngram_size in range(2, self.max_ngram_size + 1):
            mix = mixed[..., 0]
            for offset in range(1, ngram_size):
                mix = torch.bitwise_xor(mix, mixed[..., offset])
            order_start = (ngram_size - 2) * self.n_head_per_ngram
            moduli = self.head_vocab_sizes[order_start : order_start + self.n_head_per_ngram]
            hash_ids.append(mix.unsqueeze(-1) % moduli)
        return torch.cat(hash_ids, dim=-1)

    def lookup(self, ngram_tokens: torch.Tensor) -> torch.Tensor:
        hashed = self.hash_ngrams(ngram_tokens.to(self.lookup_table.device))
        return self.multi_head_embedding(hashed).flatten(-2)

    def forward(
        self, hidden_states: torch.Tensor, lookup: torch.Tensor, engram_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the residual to add to `[batch, tokens, hc_mult, hidden_size]` hidden streams."""
        embeddings = lookup.to(hidden_states).unflatten(-1, (self.num_hash_heads, -1))
        if self.fp8_embedding:
            embeddings = _fp8_round_trip(embeddings)
        embeddings = torch.stack(
            [norm(embeddings[:, :, head]) for head, norm in enumerate(self.lookup_per_head_norms)], dim=2
        )
        embeddings = embeddings.flatten(start_dim=-2)

        gates = []
        for hc_index in range(self.hc_mult):
            key = self.norm_key[hc_index](self.key_projs[hc_index](embeddings))
            query = self.norm_query[hc_index](hidden_states[:, :, hc_index])
            gate = (key * query).sum(dim=-1) * self.hidden_size**-0.5
            # A square root on the magnitude keeps the gate responsive once the dot product grows.
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gates.append(gate.sigmoid())
        gates = torch.stack(gates, dim=2).unsqueeze(-1)

        main_signal = self.unified_pre_gamma * self.unified_rmsnorm(self.value_proj(embeddings))
        branch = self.unified_per_hc_scales(main_signal)
        engram_output = gates * main_signal.unsqueeze(2) + branch
        return engram_output.masked_fill(~engram_mask[:, :, None, None], 0.0)


class HYV4FlashUnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # We compute the inverse (i.e. we do not apply `x * ...`)
        return torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.variance_epsilon).to(x.dtype)


class HYV4FlashHyperConnection(nn.Module):
    """
    Independent Hyper-Connection following the DeepSeek-V4 form (parameters on the module).

    The overall difference lies in the dropping of the `comb` output which skips the sinkhorn part of the algorithm.
    """

    def __init__(self, config: HYV4FlashConfig):
        super().__init__()
        self.hc_mult = config.hc_mult  # number of streams, referred as N below
        self.hc_eps = config.hc_eps
        self.input_norm = HYV4FlashUnweightedRMSNorm(eps=config.rms_norm_eps)
        concatenated_weights_size = 2 * self.hc_mult  # noqa: F841
        self.fn = nn.Parameter(
            torch.empty(concatenated_weights_size, self.hc_mult * config.hidden_size, dtype=torch.float32)
        )
        self.base = nn.Parameter(torch.empty(concatenated_weights_size, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(2, dtype=torch.float32))
        self.hc_post_magnitude = config.hc_magnitude

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Independent HC implementation with forced fp32 application"""
        # Key difference is to force fp32 in any case
        device_type = hidden_streams.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            flat = hidden_streams.flatten(2).float()
            # Norm as residual
            mixes = F.linear(flat, self.fn.float()) * self.input_norm(flat)

            # Can be seen as non-combined variation of the DSv4 implementation
            pre_b, post_b = self.base.split(self.hc_mult, dim=-1)
            pre_scale, post_scale = self.scale.unbind(0)
            pre_logits, post_logits = mixes.split(self.hc_mult, dim=-1)

            pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + self.hc_eps
            # Magnitude can be set within the config (difference to the constant to 2 in dsv4)
            post = self.hc_post_magnitude * torch.sigmoid(post_logits * post_scale + post_b) + self.hc_eps
            out = torch.sum(pre.unsqueeze(-1) * hidden_streams, dim=2)

        return post, out.to(hidden_streams.dtype)


class HYV4FlashDecoderLayer(nn.Module):
    """Similar to DSv4 but with a different Hyper Connection and mixed MLP/MoE patterns"""

    def __init__(self, config: HYV4FlashTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = HYV4FlashAttention(config, layer_idx)
        self.mlp = HYV4FlashMoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else HYV4FlashMLP(config)
        self.input_layernorm = HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_hc = HYV4FlashHyperConnection(config).to(dtype=torch.float32)
        self.ffn_hc = HYV4FlashHyperConnection(config).to(dtype=torch.float32)
        self.attention_type = config.layer_types[layer_idx]
        self.post_self_attn_layernorm = HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Dense layers apply their sandwich norm right after the MLP; MoE layers carry `combine_output_norm`
        # inside the block so `HYV4FlashMLP` stays plain for both dense layers and `shared_experts`.
        self.post_mlp_layernorm = (
            nn.Identity()
            if config.mlp_layer_types[layer_idx] == "sparse"
            else HYV4FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        )
        self.engram_layer = None
        if config.engram_layer_ids is not None and layer_idx + 1 in config.engram_layer_ids:
            self.engram_layer = HYV4FlashEngramLayer(config, layer_idx + 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        dtype = hidden_states.dtype

        residual = hidden_states
        post, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = (post.float().unsqueeze(-1) * hidden_states.float().unsqueeze(-2) + residual.float()).to(dtype)

        residual = hidden_states
        post, hidden_states = self.ffn_hc(hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.post_mlp_layernorm(self.mlp(hidden_states))
        hidden_states = (post.float().unsqueeze(-1) * hidden_states.float().unsqueeze(-2) + residual.float()).to(dtype)

        return hidden_states


class HYV4FlashHyperHead(nn.Module):
    """Final HC-stream collapse; used by `HYV4FlashModel` before the shared RMSNorm."""

    def __init__(self, config: HYV4FlashConfig):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.input_norm = HYV4FlashUnweightedRMSNorm(eps=config.rms_norm_eps)
        self.eps = config.hc_eps
        self.hc_fn = nn.Parameter(torch.empty(self.hc_mult, self.hc_mult * config.hidden_size, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Key difference is to force fp32 in any case
        device_type = x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            flat = x.flatten(-2).float()
            # Norm as residual
            mixes = F.linear(flat, self.hc_fn.float()) * self.input_norm(flat)
            pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.eps
            out = (pre.unsqueeze(-1) * x).sum(dim=-2)
        return out.to(x.dtype)
