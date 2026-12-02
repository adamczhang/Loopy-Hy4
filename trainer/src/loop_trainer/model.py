from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


class DecoderBackend(nn.Module, ABC):
    """A decoder with a flat [batch, tokens, hidden_size * hc_mult] residual stream."""

    arch: str
    hidden_size: int
    hc_mult: int = 1
    engram_rule: str = "anchor"
    vocab_size: int

    @property
    @abstractmethod
    def layers(self) -> nn.ModuleList: ...

    @abstractmethod
    def embed(self, ids: Tensor, attention_mask: Tensor | None) -> tuple[Tensor, Any]: ...

    def prelude(self, ids: Tensor, attention_mask: Tensor | None, end: int) -> tuple[Tensor, Any]:
        """Return the core anchor, including any backend-specific entry work that runs once."""
        hidden, context = self.embed(ids, attention_mask)
        for index in range(end):
            hidden = self.run_layer(index, hidden, context, pass_index=0)
        return hidden, context

    def cache_lookups(self, context: Any) -> dict[int, Tensor]:
        return {}

    def resume_prelude(
        self, ids: Tensor, anchor: Tensor, lookups: dict[int, Tensor], core_start: int,
    ) -> tuple[Tensor, Any]:
        if lookups or anchor.shape != (*ids.shape, self.hidden_size * self.hc_mult):
            raise ValueError("Invalid cached anchor or unexpected lookup rows")
        return anchor, self.context_from_anchor(ids, None, anchor)

    def context_from_anchor(self, ids: Tensor, attention_mask: Tensor | None, hidden: Tensor) -> Any:
        raise NotImplementedError("This decoder does not support cached anchors")

    @abstractmethod
    def run_layer(self, index: int, hidden: Tensor, context: Any, pass_index: int) -> Tensor:
        """Run one layer, leaving the context reusable during replay and recomputation."""

    @abstractmethod
    def head(self, hidden: Tensor) -> Tensor: ...

    @property
    def adapter_device(self) -> torch.device:
        return next(self.parameters()).device

    def lora_module_path(self, export_path: str) -> str:
        return export_path

    def validate_loop(self, core_start: int, core_end: int) -> None:
        """Check that the layer interval supports the backend's recurrence rules."""

    @abstractmethod
    def lora_targets(self, index: int) -> tuple[str, ...]:
        """Return export projection names. Targets need feature widths and a tensor forward.

        Override lora_module_path when the projection lives at a different layer-relative path.
        Packed routed experts may stay frozen behind latent projections or a router score projection.
        """


@dataclass
class Qwen2Context:
    masks: dict[str, Tensor | None]
    position_ids: Tensor
    cache_position: Tensor
    rotary: tuple[Tensor, Tensor]


class Qwen2Backend(DecoderBackend):
    arch = "qwen2"

    def __init__(self, base: Qwen2ForCausalLM):
        super().__init__()
        self.base = base
        self.hidden_size = base.config.hidden_size
        self.vocab_size = base.config.vocab_size

    @classmethod
    def from_local(
        cls, path: Path, dtype: torch.dtype, *, phase: str = "online",
        core_start: int = 0, device: torch.device = torch.device("cpu"),
    ) -> "Qwen2Backend":
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local Qwen2 base directory: {path}")
        if phase != "online":
            from .weights import load_text_phase

            config = Qwen2Config.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
            return cls(load_text_phase(
                path, Qwen2ForCausalLM, config, device=device, dtype=dtype, core_start=core_start, phase=phase,
            ))
        base = Qwen2ForCausalLM.from_pretrained(
            path, dtype=dtype, local_files_only=True, use_safetensors=True,
        )
        return cls(base.to(device))

    @property
    def adapter_device(self):
        return self.base.lm_head.weight.device

    @property
    def layers(self) -> nn.ModuleList:
        return self.base.model.layers

    def embed(self, ids: Tensor, attention_mask: Tensor | None) -> tuple[Tensor, Qwen2Context]:
        hidden = self.base.model.embed_tokens(ids)
        return hidden, self.context_from_anchor(ids, attention_mask, hidden)

    def context_from_anchor(self, ids: Tensor, attention_mask: Tensor | None, hidden: Tensor):
        decoder = self.base.model
        cache_position = torch.arange(ids.shape[1], device=ids.device)
        position_ids = cache_position.unsqueeze(0)
        mask_kwargs = dict(
            config=decoder.config,
            input_embeds=hidden,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        masks = {"full_attention": create_causal_mask(**mask_kwargs)}
        if decoder.has_sliding_layers:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        return Qwen2Context(
            masks, position_ids, cache_position, decoder.rotary_emb(hidden, position_ids),
        )

    def run_layer(self, index: int, hidden: Tensor, context: Qwen2Context, pass_index: int) -> Tensor:
        layer = self.layers[index]
        return layer(
            hidden,
            attention_mask=context.masks[layer.attention_type],
            position_ids=context.position_ids,
            cache_position=context.cache_position,
            position_embeddings=context.rotary,
            use_cache=False,
        )

    def head(self, hidden: Tensor) -> Tensor:
        return self.base.lm_head(self.base.model.norm(hidden))

    def lora_targets(self, index: int) -> tuple[str, ...]:
        return (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        )
