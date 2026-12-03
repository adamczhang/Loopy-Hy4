"""Optimizer groups and schedule adapted from loopedqwen-next (MIT)."""

from dataclasses import dataclass
from math import cos, isfinite, pi

import torch


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float = 1e-4
    lora_lr: float = 2.5e-5
    gate_lr_mult: float = 15.0
    weight_decay: float = 0.01
    warmup_steps: int = 15
    min_lr_ratio: float = 0.1
    gate_clip_norm: float = 1.0
    lora_clip_norm: float = 1.0

    def __post_init__(self):
        positive = (self.learning_rate, self.lora_lr, self.gate_lr_mult, self.gate_clip_norm, self.lora_clip_norm)
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Learning rates, gate multiplier and clip limits must be finite and positive")
        if not isfinite(self.weight_decay) or self.weight_decay < 0 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid weight decay or minimum LR ratio")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")


def build_optimizer(tensors, cfg: OptimizerConfig):
    gates, projections, loras = [], [], []
    for name, parameter in tensors.items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in {"lora_a", "lora_b"}:
            loras.append(parameter)
        elif leaf in {"entry_a", "entry_b", "mix_a", "mix_b"}:
            projections.append(parameter)
        else:
            # Includes normalizer gains and all horizon modulation terms.
            gates.append(parameter)
    groups = [
        {"params": params, "lr": rate, "base_lr": rate, "weight_decay": decay, "group_name": name}
        for name, params, rate, decay in (
            ("gates", gates, cfg.learning_rate * cfg.gate_lr_mult, 0.0),
            ("entry_mixers", projections, cfg.learning_rate, cfg.weight_decay),
            ("loras", loras, cfg.lora_lr, cfg.weight_decay),
        )
        if params
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8), gates, projections + loras


def cosine_lr_multiplier(step: int, total: int, cfg: OptimizerConfig) -> float:
    """Use the upstream zero-based step schedule."""
    warmup = cfg.warmup_steps
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + cos(pi * progress))
