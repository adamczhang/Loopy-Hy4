"""Moonlight using the released DeepSeek-V3 decoder with differentiable routed experts."""

from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
from transformers.masking_utils import create_causal_mask
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter

from .model import DecoderBackend, Qwen2Context


class MoonlightRouter(DeepseekV3TopkRouter):
    """Expose the score projection before sigmoid and selection bias for LoRA."""

    def __init__(self, stock: DeepseekV3TopkRouter):
        nn.Module.__init__(self)
        self.config = stock.config
        self.top_k = stock.top_k
        self.n_routed_experts = stock.n_routed_experts
        self.routed_scaling_factor = stock.routed_scaling_factor
        self.n_group = stock.n_group
        self.topk_group = stock.topk_group
        self.norm_topk_prob = stock.norm_topk_prob
        self.projection = nn.Linear(
            self.config.hidden_size, self.n_routed_experts, bias=False,
            device="meta", dtype=torch.float32,
        )
        self.projection.weight = nn.Parameter(stock.weight.detach().float(), requires_grad=False)
        self.register_buffer("e_score_correction_bias", stock.e_score_correction_bias.float())

    def forward(self, hidden_states):
        scores = self.projection(hidden_states.reshape(-1, self.config.hidden_size).float()).sigmoid()
        indices = self.get_topk_indices(scores)
        weights = scores.gather(1, indices)
        if self.top_k > 1 and self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return indices, weights * self.routed_scaling_factor


class MoonlightBackend(DecoderBackend):
    arch = "deepseek_v3"

    def __init__(self, base: DeepseekV3ForCausalLM):
        super().__init__()
        self.base = base
        self.hidden_size = base.config.hidden_size
        self.vocab_size = base.config.vocab_size
        for layer in self.layers:
            if hasattr(getattr(layer, "mlp", None), "gate"):
                layer.mlp.gate = MoonlightRouter(layer.mlp.gate)

    @classmethod
    def from_local(
        cls, path: Path, dtype: torch.dtype, *, phase: str = "online",
        core_start: int = 0, device: torch.device = torch.device("cpu"),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local Moonlight directory: {path}")
        # Use the released implementation. Moonlight's bundled moe_infer is no_grad.
        config = DeepseekV3Config.from_pretrained(path, local_files_only=True, attn_implementation="eager")
        if phase != "online":
            from .weights import load_text_phase

            return cls(load_text_phase(
                path, DeepseekV3ForCausalLM, config, device=device, dtype=dtype, core_start=core_start, phase=phase,
            ))
        base = DeepseekV3ForCausalLM.from_pretrained(
            path, config=config, dtype=dtype, local_files_only=True,
            use_safetensors=True, attn_implementation="eager",
        )
        return cls(base.to(device))

    @property
    def adapter_device(self):
        return self.base.lm_head.weight.device

    @property
    def layers(self) -> nn.ModuleList:
        return self.base.model.layers

    def embed(self, ids: Tensor, attention_mask: Tensor | None):
        hidden = self.base.model.embed_tokens(ids)
        return hidden, self.context_from_anchor(ids, attention_mask, hidden)

    def context_from_anchor(self, ids: Tensor, attention_mask: Tensor | None, hidden: Tensor):
        decoder = self.base.model
        positions = torch.arange(ids.shape[1], device=ids.device)
        position_ids = positions.unsqueeze(0)
        mask = create_causal_mask(
            config=decoder.config, input_embeds=hidden, attention_mask=attention_mask,
            cache_position=positions, past_key_values=None, position_ids=position_ids,
        )
        return Qwen2Context(
            {"full_attention": mask}, position_ids, positions, decoder.rotary_emb(hidden, position_ids),
        )

    def run_layer(self, index: int, hidden: Tensor, context: Qwen2Context, pass_index: int):
        return self.layers[index](
            hidden, attention_mask=context.masks["full_attention"], position_ids=context.position_ids,
            cache_position=context.cache_position, position_embeddings=context.rotary, use_cache=False,
        )

    def head(self, hidden: Tensor):
        return self.base.lm_head(self.base.model.norm(hidden))

    def lora_targets(self, index: int):
        layer = self.layers[index]
        query = ("self_attn.q_proj",) if layer.self_attn.q_lora_rank is None else (
            "self_attn.q_a_proj", "self_attn.q_b_proj",
        )
        attention = query + ("self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.o_proj")
        if hasattr(layer.mlp, "shared_experts"):
            return attention + (
                "mlp.gate", "mlp.shared_experts.gate_proj",
                "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj",
            )
        return attention + ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    def lora_module_path(self, export_path: str) -> str:
        return "mlp.gate.projection" if export_path == "mlp.gate" else export_path
