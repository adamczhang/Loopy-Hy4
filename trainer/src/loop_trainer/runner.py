from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .adapters import NORM_EPS, CrossPassMixer, HorizonLoRA, WorkspaceEntry, active_lora
from .config import LoopConfig
from .model import DecoderBackend


class LoopRunner(nn.Module):
    def __init__(self, backend: DecoderBackend, config: LoopConfig):
        super().__init__()
        if config.core_end + config.coda_lora_layers > len(backend.layers):
            raise ValueError("Core and coda must fit within the decoder layer list")
        backend.validate_loop(config.core_start, config.core_end)
        self.backend = backend.requires_grad_(False).eval()
        self.config = config

        device = backend.adapter_device
        width = backend.hidden_size * backend.hc_mult
        slots = config.slots if config.per_pass_conditioning else 0
        self.workspace_entry = WorkspaceEntry(backend.hidden_size, width, config.entry_rank, slots, device)
        self.mixers = nn.ModuleList(
            CrossPassMixer(backend.hidden_size, width, config.mixer_rank, slots, device)
            for _ in range(config.core_start, config.core_end)
        )

        self._loras: dict[str, HorizonLoRA] = {}
        for index in range(config.core_start, config.core_end + config.coda_lora_layers):
            layer = backend.layers[index]
            is_core = index < config.core_end
            if is_core:
                prefix = f"core_steps.{index - config.core_start}.layer"
            else:
                prefix = f"coda.{index - config.core_end}"
            for path in backend.lora_targets(index):
                module_path = backend.lora_module_path(path)
                base = layer.get_submodule(module_path)
                lora = HorizonLoRA(
                    base, config.lora_rank, config.lora_alpha, slots if is_core else 0,
                    fallback_device=device,
                )
                layer.set_submodule(module_path, lora)
                self._loras[f"{prefix}.{path}"] = lora

    def train(self, mode: bool = True) -> "LoopRunner":
        super().train(mode)
        self.backend.eval()
        return self

    def adapter_tensors(self) -> dict[str, nn.Parameter]:
        result = {f"workspace_entry.{key}": p for key, p in self.workspace_entry.named_parameters()}
        for index, mixer in enumerate(self.mixers):
            result.update({f"core_steps.{index}.mixer.{key}": p for key, p in mixer.named_parameters()})
        for prefix, lora in self._loras.items():
            result.update({f"{prefix}.{key}": p for key, p in lora.named_parameters(recurse=False)})
        return result

    def export_config(self, base: dict[str, str]) -> dict:
        cfg = self.config
        return {
            "core_start": cfg.core_start,
            "core_end": cfg.core_end,
            "lora_rank": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "mixer_rank": cfg.mixer_rank,
            "entry_rank": cfg.entry_rank,
            "coda_lora_layers": cfg.coda_lora_layers,
            "per_pass_conditioning": cfg.per_pass_conditioning,
            "mode": "gated_workspace",
            "loop_cd_omega": 0,
            "t_max": cfg.t_max,
            "arch": self.backend.arch,
            "hidden_size": self.backend.hidden_size,
            "hc_mult": self.backend.hc_mult,
            "norm_eps": NORM_EPS,
            "engram_rule": self.backend.engram_rule,
            "route_rule": "fresh",
            "base": base,
        }

    def _run_layer(
        self, hidden: Tensor, previous: Tensor | None = None, *, index: int, context: Any,
        pass_index: int, slots: tuple[int, ...] | None, mixer: CrossPassMixer | None = None,
    ) -> Tensor:
        if mixer is not None:
            hidden = mixer(hidden, previous, slots or None)
        token = active_lora.set(slots)
        try:
            return self.backend.run_layer(index, hidden, context, pass_index)
        finally:
            active_lora.reset(token)

    def _adapted_layer(
        self, index: int, hidden: Tensor, context: Any, pass_index: int, slots: tuple[int, ...] | None,
        *, mixer: CrossPassMixer | None = None, previous: Tensor | None = None,
    ) -> Tensor:
        run = partial(
            self._run_layer, index=index, context=context, pass_index=pass_index, slots=slots, mixer=mixer,
        )
        return self._checkpoint(run, hidden, previous)

    def _checkpoint(self, function, *args):
        if self.config.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def _coda(self, hidden: Tensor, context: Any, pass_index: int) -> Tensor:
        for index in range(self.config.core_end, len(self.backend.layers)):
            use_lora = pass_index > 0 and index < self.config.core_end + self.config.coda_lora_layers
            hidden = self._adapted_layer(index, hidden, context, pass_index, () if use_lora else None)
        return hidden

    def hidden_states(
        self, ids: Tensor, *, attention_mask: Tensor | None = None,
        passes: int | None = None, return_teacher: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        with torch.no_grad():
            anchor, context = self.backend.prelude(ids, attention_mask, self.config.core_start)
        return self.hidden_from_anchor(anchor, context, passes=passes, return_teacher=return_teacher)

    def hidden_from_anchor(
        self, anchor: Tensor, context: Any, *, passes: int | None = None, return_teacher: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        cfg = self.config
        passes = cfg.T if passes is None else passes
        if passes < 1:
            raise ValueError("Pass count must be positive")
        with torch.no_grad():
            previous = anchor
            for index in range(cfg.core_start, cfg.core_end):
                previous = self._run_layer(previous, index=index, context=context, pass_index=0, slots=None)
            if passes == 1:
                hidden = self._coda(previous, context, 0)
                return hidden, hidden if return_teacher else None
            teacher = self._coda(previous, context, 0) if return_teacher else None

        for pass_index in range(1, passes):
            slots = cfg.pass_slots(pass_index, passes) if cfg.per_pass_conditioning else None
            hidden = self._checkpoint(self.workspace_entry, anchor, previous, slots)
            for index, mixer in enumerate(self.mixers, start=cfg.core_start):
                hidden = self._adapted_layer(
                    index, hidden, context, pass_index, slots or (), mixer=mixer, previous=previous,
                )
            previous = hidden
        return self._coda(previous, context, passes - 1), teacher

    def forward(self, ids: Tensor, *, attention_mask: Tensor | None = None, passes: int | None = None) -> Tensor:
        hidden, _ = self.hidden_states(ids, attention_mask=attention_mask, passes=passes)
        return self.backend.head(hidden)
