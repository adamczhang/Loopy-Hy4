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
    retention_kl_weight: float = 1.0
    kl_positions: str = "answer"

    def __post_init__(self):
        weights = (self.ce_weight, self.kl_weight, self.stop_weight)
        if any(not isfinite(w) or w < 0 for w in (*weights, self.retention_kl_weight)) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and not all zero")
        if self.kl_positions not in {"answer", "all"}:
            raise ValueError("kl_positions must be answer or all")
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
    student: Tensor, teacher: Tensor | None, targets: Tensor, ce_mask: Tensor,
    kl_mask: Tensor, kl_weights: Tensor, think_mask: Tensor | None, *, model: LoopRunner, is_stop: Tensor | None,
) -> Tensor:
    logits = model.backend.head(student).float()
    log_probs = F.log_softmax(logits, dim=-1)
    target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ce = -(ce_mask * target_log_probs).sum()
    kl = weighted_kl = stop = logits.new_zeros(())
    if teacher is not None:
        with torch.no_grad():
            teacher_logits = model.backend.head(teacher).float()
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        per_token_kl = F.kl_div(log_probs, teacher_log_probs, log_target=True, reduction="none").sum(-1)
        masked_kl = per_token_kl * kl_mask
        kl = masked_kl.sum()
        weighted_kl = (masked_kl * kl_weights).sum()
        if is_stop is not None:
            per_token_stop = F.kl_div(
                _stop_log_probs(logits, is_stop), _stop_log_probs(teacher_logits, is_stop),
                log_target=True, reduction="none",
            ).sum(-1)
            stop = (per_token_stop * think_mask).sum()
    return torch.stack((ce, kl, weighted_kl, stop))


def training_loss(
    model: LoopRunner, ids: Tensor, loss_mask: Tensor, cfg: LossConfig, *,
    prelude: tuple[Tensor, Any] | None = None, think_mask: Tensor | None = None,
    answer_mask: Tensor | None = None, passes: int | None = None,
) -> dict[str, Tensor]:
    """Score unpadded sequences with target-aligned CE/answer and predictor-aligned think masks.

    When answer_mask is omitted, answer-only KL uses the CE mask. Retention
    callers supply the teacher answer mask separately from the zero CE mask.
    """
    if ids.ndim != 2 or ids.shape != loss_mask.shape or ids.numel() == 0 or ids.shape[1] < 2:
        raise ValueError("ids and loss_mask must have matching [batch, tokens >= 2] shapes")
    if answer_mask is not None and answer_mask.shape != ids.shape:
        raise ValueError("answer_mask must be token-aligned")
    if think_mask is not None and think_mask.shape != ids.shape:
        raise ValueError("think_mask must be token-aligned")
    stop_mask = think_mask[:, :-1].reshape(-1) if cfg.stop_weight and think_mask is not None else None
    is_stop = None
    if stop_mask is not None:
        vocab = model.backend.vocab_size
        if min(cfg.stop_ids) < 0 or max(cfg.stop_ids) >= vocab or len(cfg.stop_ids) >= vocab:
            raise ValueError("stop_ids must specify a strict subset of the vocabulary")
        is_stop = torch.zeros(vocab, device=ids.device, dtype=torch.bool)
        is_stop[list(cfg.stop_ids)] = True

    return_teacher = bool(cfg.kl_weight or cfg.retention_kl_weight or is_stop is not None)
    if prelude is None:
        student, teacher = model.hidden_states(ids, passes=passes, return_teacher=return_teacher)
    else:
        student, teacher = model.hidden_from_anchor(*prelude, passes=passes, return_teacher=return_teacher)
    student = student[:, :-1].flatten(0, 1)
    if teacher is not None:
        teacher = teacher[:, :-1].flatten(0, 1)
    targets = ids[:, 1:].reshape(-1)
    target_mask = loss_mask[:, 1:]
    ce_mask = target_mask.reshape(-1)
    if cfg.kl_positions == "all":
        kl_mask = torch.ones_like(ce_mask, dtype=torch.bool)
    else:
        kl_mask = ce_mask if answer_mask is None else answer_mask[:, 1:].reshape(-1)
    kl_denom = kl_mask.sum().clamp_min(1)
    kl_weights = torch.where(
        target_mask.any(dim=1, keepdim=True), cfg.kl_weight, cfg.retention_kl_weight,
    ).expand_as(target_mask).reshape(-1)
    score = partial(_score_chunk, model=model, is_stop=is_stop)
    chunk_totals = []
    for start in range(0, targets.numel(), cfg.head_chunk_size):
        sl = slice(start, start + cfg.head_chunk_size)
        args = (
            student[sl], teacher[sl] if teacher is not None else None, targets[sl], ce_mask[sl],
            kl_mask[sl], kl_weights[sl], stop_mask[sl] if stop_mask is not None else None,
        )
        if student.requires_grad:
            # Recompute vocabulary-sized intermediates instead of saving one set per token.
            chunk_totals.append(checkpoint(score, *args, use_reentrant=False))
        else:
            chunk_totals.append(score(*args))
    ce_sum, kl_sum, weighted_kl_sum, stop_sum = torch.stack(chunk_totals).sum(dim=0).unbind()
    ce = ce_sum / ce_mask.sum().clamp_min(1)
    kl = kl_sum / kl_denom
    stop = stop_sum if stop_mask is None else stop_sum / stop_mask.sum().clamp_min(1)
    loss = cfg.ce_weight * ce + weighted_kl_sum / kl_denom + cfg.stop_weight * stop
    return {"loss": loss, "ce": ce, "kl": kl, "stop": stop}
