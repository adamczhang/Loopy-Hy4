"""Next-token SFT and the online T=1 KL and stop guard from train_fp8_sft.py."""

from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .runner import LoopRunner


@dataclass(frozen=True)
class LossConfig:
    ce_weight: float = 1.0
    kl_weight: float = 0.2
    stop_weight: float = 0.15
    stop_ids: tuple[int, ...] = ()
    head_chunk_size: int = 64

    def __post_init__(self):
        weights = (self.ce_weight, self.kl_weight, self.stop_weight)
        if any(not isfinite(w) or w < 0 for w in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and not all zero")
        if self.head_chunk_size < 1:
            raise ValueError("head_chunk_size must be positive")
        if self.stop_weight and not self.stop_ids:
            raise ValueError("stop_ids are required when the stop guard is active")
        if len(set(self.stop_ids)) != len(self.stop_ids):
            raise ValueError("stop_ids must be unique")


def _stop_log_probs(logits: Tensor, is_stop: Tensor) -> Tensor:
    log_stop = logits.masked_fill(~is_stop, -torch.inf).logsumexp(dim=-1)
    log_continue = logits.masked_fill(is_stop, -torch.inf).logsumexp(dim=-1)
    return F.log_softmax(torch.stack((log_stop, log_continue), dim=-1), dim=-1)


def _score_chunk(
    student: Tensor, teacher: Tensor | None, targets: Tensor, ce_mask: Tensor, *,
    model: LoopRunner, cfg: LossConfig, is_stop: Tensor | None,
) -> Tensor:
    logits = model.backend.head(student).float()
    log_probs = F.log_softmax(logits, dim=-1)
    target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ce = -(ce_mask * target_log_probs).sum()
    kl = stop = logits.new_zeros(())
    if teacher is not None:
        with torch.no_grad():
            teacher_logits = model.backend.head(teacher).float()
        if cfg.kl_weight:
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
            kl = F.kl_div(log_probs, teacher_log_probs, log_target=True, reduction="sum")
        if is_stop is not None:
            stop = F.kl_div(
                _stop_log_probs(logits, is_stop), _stop_log_probs(teacher_logits, is_stop),
                log_target=True,
                reduction="sum",
            )
    return torch.stack((ce, kl, stop))


def training_loss(
    model: LoopRunner, ids: Tensor, loss_mask: Tensor, cfg: LossConfig, *,
    prelude: tuple[Tensor, Any] | None = None,
) -> dict[str, Tensor]:
    """Score a batch of unpadded sequences with a token-aligned CE mask."""
    if ids.ndim != 2 or ids.shape != loss_mask.shape or ids.numel() == 0 or ids.shape[1] < 2:
        raise ValueError("ids and loss_mask must have matching [batch, tokens >= 2] shapes")
    is_stop = None
    if cfg.stop_weight:
        vocab = model.backend.vocab_size
        if min(cfg.stop_ids) < 0 or max(cfg.stop_ids) >= vocab or len(cfg.stop_ids) >= vocab:
            raise ValueError("stop_ids must specify a strict subset of the vocabulary")
        is_stop = torch.zeros(vocab, device=ids.device, dtype=torch.bool)
        is_stop[list(cfg.stop_ids)] = True

    return_teacher = bool(cfg.kl_weight or cfg.stop_weight)
    if prelude is None:
        student, teacher = model.hidden_states(ids, return_teacher=return_teacher)
    else:
        student, teacher = model.hidden_from_anchor(*prelude, return_teacher=return_teacher)
    student = student[:, :-1].flatten(0, 1)
    if teacher is not None:
        teacher = teacher[:, :-1].flatten(0, 1)
    targets = ids[:, 1:].reshape(-1)
    ce_mask = loss_mask[:, 1:].reshape(-1)
    score = partial(_score_chunk, model=model, cfg=cfg, is_stop=is_stop)
    chunk_totals = []
    for start in range(0, targets.numel(), cfg.head_chunk_size):
        sl = slice(start, start + cfg.head_chunk_size)
        args = (student[sl], teacher[sl] if teacher is not None else None, targets[sl], ce_mask[sl])
        if student.requires_grad:
            # Recompute vocabulary-sized intermediates instead of saving one set per token.
            chunk_totals.append(checkpoint(score, *args, use_reentrant=False))
        else:
            chunk_totals.append(score(*args))
    ce_sum, kl_sum, stop_sum = torch.stack(chunk_totals).sum(dim=0).unbind()
    ce = ce_sum / ce_mask.sum().clamp_min(1)
    kl = kl_sum / targets.numel()
    stop = stop_sum / targets.numel()
    loss = cfg.ce_weight * ce + cfg.kl_weight * kl + cfg.stop_weight * stop
    return {"loss": loss, "ce": ce, "kl": kl, "stop": stop}
