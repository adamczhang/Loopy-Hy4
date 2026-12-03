"""Entry, mixer and LoRA adapted from loopedqwen-next, Copyright 2026 Jason Titus (MIT)."""

from contextvars import ContextVar
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NORM_EPS = 1e-6

# None disables LoRA, () enables coda LoRA, and a pair selects core horizon slots.
# Runner scopes this to one layer call, including during checkpoint recomputation.
active_lora: ContextVar[tuple[int, ...] | None] = ContextVar("active_lora", default=None)


def _normal(*shape: int, std: float, device: torch.device) -> nn.Parameter:
    return nn.Parameter(torch.randn(shape, dtype=torch.float32, device=device) * std)


def _zeros(*shape: int, device: torch.device) -> nn.Parameter:
    return nn.Parameter(torch.zeros(shape, dtype=torch.float32, device=device))


class GroupedRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, width: int, device: torch.device):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32, device=device))

    def rms(self, x: Tensor) -> Tensor:
        streams = x.unflatten(-1, (-1, self.hidden_size))
        return (streams.square().mean(dim=-1, keepdim=True) + NORM_EPS).sqrt()

    def forward(self, x: Tensor) -> Tensor:
        x = x.float()
        return (x.unflatten(-1, (-1, self.hidden_size)) / self.rms(x)).flatten(-2) * self.weight


class WorkspaceEntry(nn.Module):
    def __init__(self, hidden_size: int, width: int, rank: int, slots: int, device: torch.device):
        super().__init__()
        self.norm_s = GroupedRMSNorm(hidden_size, width, device)
        self.norm_a = GroupedRMSNorm(hidden_size, width, device)
        self.entry_a = _normal(rank, 2 * width, std=1 / sqrt(2 * width), device=device)
        self.entry_b = _normal(width, rank, std=1e-3, device=device)
        self.g_state_base = _zeros(width, device=device)
        self.g_mix_base = _zeros(width, device=device)
        if slots:
            self.g_state_pass = _zeros(slots, width, device=device)
            self.g_state_rem = _zeros(slots, width, device=device)
            self.g_mix_pass = _zeros(slots, width, device=device)
            self.g_mix_rem = _zeros(slots, width, device=device)

    def forward(self, anchor: Tensor, previous: Tensor, slots: tuple[int, int] | None) -> Tensor:
        state_gate, mix_gate = self.g_state_base, self.g_mix_base
        if slots is not None:
            p, r = slots
            state_gate = state_gate + self.g_state_pass[p] + self.g_state_rem[r]
            mix_gate = mix_gate + self.g_mix_pass[p] + self.g_mix_rem[r]

        a = anchor.float()
        ns, na = self.norm_s(previous), self.norm_a(a)
        matched = (ns.unflatten(-1, (-1, self.norm_s.hidden_size)) * self.norm_a.rms(a)).flatten(-2)
        delta = F.linear(F.linear(torch.cat((ns, na), dim=-1), self.entry_a), self.entry_b)
        return (a + state_gate.tanh() * (matched - a) + mix_gate * delta).to(anchor.dtype)


class CrossPassMixer(nn.Module):
    def __init__(self, hidden_size: int, width: int, rank: int, slots: int, device: torch.device):
        super().__init__()
        self.norm = GroupedRMSNorm(hidden_size, width, device)
        self.mix_a = _normal(rank, width, std=1 / sqrt(width), device=device)
        self.mix_b = _normal(width, rank, std=1e-3, device=device)
        self.gamma = _zeros(width, device=device)
        self.delta_kappa = _zeros(width, device=device)
        if slots:
            self.gamma_pass = _zeros(slots, width, device=device)
            self.gamma_rem = _zeros(slots, width, device=device)
            self.dkappa_pass = _zeros(slots, width, device=device)
            self.dkappa_rem = _zeros(slots, width, device=device)

    def forward(self, hidden: Tensor, previous: Tensor, slots: tuple[int, int] | None) -> Tensor:
        gamma, dkappa = self.gamma, self.delta_kappa
        if slots is not None:
            p, r = slots
            gamma = gamma + self.gamma_pass[p] + self.gamma_rem[r]
            dkappa = dkappa + self.dkappa_pass[p] + self.dkappa_rem[r]

        x = hidden.float()
        delta = F.linear(F.linear(self.norm(previous), self.mix_a), self.mix_b)
        return (x + dkappa * x + gamma * delta).to(hidden.dtype)


class HorizonLoRA(nn.Module):
    def __init__(
        self, base: nn.Module, rank: int, alpha: float, slots: int, *, fallback_device: torch.device,
    ):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.in_features = getattr(base, "in_features", None)
        self.out_features = getattr(base, "out_features", None)
        if any(type(width) is not int or width < 1 for width in (self.in_features, self.out_features)):
            raise TypeError("LoRA targets must declare positive in_features and out_features")
        storage = next(base.parameters(), None)
        if storage is None:
            storage = next(base.buffers(), None)
        device = storage.device if storage is not None else fallback_device
        self.lora_a = _normal(rank, self.in_features, std=1 / sqrt(self.in_features), device=device)
        self.lora_b = _zeros(self.out_features, rank, device=device)
        if slots:
            self.pass_delta = _zeros(slots, rank, device=device)
            self.rem_delta = _zeros(slots, rank, device=device)

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        output = self.base(x, *args, **kwargs)
        slots = active_lora.get()
        if slots is None:
            return output

        # Fold the rank factors as the plugin does, with a FP32 adapter matmul.
        b = self.lora_b
        if slots:
            p, r = slots
            b = b * (1 + self.pass_delta[p] + self.rem_delta[r])
        return output + F.linear(F.linear(x.float(), self.lora_a), b * self.scale).to(output.dtype)
