"""Frozen, on-demand m350 weights and their activation-only gradients."""

from contextlib import contextmanager
from math import prod
from threading import Lock

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .rad import RadFile, RadTensor
from .rad_decode import decode_engram_rows, decode_rows


class RadWeightProvider:
    """Packed source and bounded decode scratch for each layer visit.

    A compiled/device decoder can replace `decode` without changing the
    layer mapping or the frozen operators. It receives logical row ranges.
    """

    def __init__(self, rad: RadFile, device: torch.device, dtype: torch.dtype):
        self.rad = rad
        self.device = device
        self.dtype = dtype
        self._expert_buffers: tuple[Tensor, Tensor] | None = None
        self._scratch_lock = Lock()
        self._scratch_done = None

    def entry(self, name: str, shape: tuple[int, ...]) -> RadTensor:
        entry = self.rad.tensors[name]
        if entry.shape != tuple(shape):
            raise ValueError(f"RAD tensor {name} has shape {entry.shape}, expected {tuple(shape)}")
        return entry

    @torch.no_grad()
    def decode(self, entry: RadTensor, start: int, stop: int) -> Tensor:
        return decode_rows(self.rad, entry, start, stop)

    def read(self, entry: RadTensor, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Materialize a resident tensor without a full FP32 staging copy."""
        rows, cols = prod(entry.shape[:-1]), entry.shape[-1]
        return self._materialize(entry, 0, rows, device, dtype).reshape(entry.shape)

    def _materialize(
        self, entry: RadTensor, start: int, stop: int, device: torch.device, dtype: torch.dtype,
    ) -> Tensor:
        value = torch.empty((stop - start, entry.shape[-1]), device=device, dtype=dtype)
        self.decode_into(value, entry, start, stop)
        return value

    @torch.no_grad()
    def decode_into(self, out: Tensor, entry: RadTensor, start: int, stop: int) -> None:
        for row in range(start, stop, 256):
            end = min(row + 256, stop)
            out[row - start:end - start].copy_(self.decode(entry, row, end))

    @contextmanager
    def expert_scratch(self, gate_up: RadTensor, down: RadTensor):
        """Lease the same two buffers to each layer visit on this device."""
        with self._scratch_lock:
            stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
            if self._scratch_done is not None:
                stream.wait_event(self._scratch_done)
            if self._expert_buffers is None:
                # A teacher/inference visit can precede a differentiable replay.
                with torch.inference_mode(False):
                    self._expert_buffers = (
                        torch.empty(gate_up.shape, device=self.device, dtype=self.dtype),
                        torch.empty(down.shape, device=self.device, dtype=self.dtype),
                    )
            try:
                yield self._expert_buffers
            finally:
                if stream is not None:
                    self._scratch_done = stream.record_event()

    def engram(self, entry: RadTensor, indices: Tensor) -> Tensor:
        return decode_engram_rows(self.rad, entry, indices).to(dtype=self.dtype)


def _expert(x: Tensor, gate_up: Tensor, down: Tensor, limit: float) -> Tensor:
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    active = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
    return F.linear(active, down)


class _FrozenRadMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, indices: Tensor, weights: Tensor, bank: "RadExperts") -> Tensor:
        hits = indices.unique().tolist()
        ctx.bank = bank
        ctx.hits = hits
        ctx.save_for_backward(x, indices, weights)
        out = torch.zeros_like(x)
        with bank.scratch() as scratch:
            for expert_id in hits:
                if expert_id == len(bank.gate_up):
                    continue
                tokens, slots = torch.where(indices == expert_id)
                routed = bank.project(x[tokens], expert_id, scratch)
                out.index_add_(0, tokens, (routed * weights[tokens, slots, None]).to(out.dtype))
        return out

    @staticmethod
    def backward(ctx, gradient: Tensor):
        x, indices, weights = ctx.saved_tensors
        dx = torch.zeros_like(x)
        dw = torch.zeros_like(weights)
        bank = ctx.bank
        with bank.scratch() as scratch:
            for expert_id in ctx.hits:
                if expert_id == len(bank.gate_up):
                    continue
                tokens, slots = torch.where(indices == expert_id)
                # Consume this expert's graph before overwriting the scratch.
                with torch.enable_grad():
                    inputs = x[tokens].detach().requires_grad_()
                    choice = weights[tokens, slots].detach().requires_grad_()
                    routed = (bank.project(inputs, expert_id, scratch) * choice[:, None]).to(x.dtype)
                    grad_inputs, grad_choice = torch.autograd.grad(routed, (inputs, choice), gradient[tokens])
                dx.index_add_(0, tokens, grad_inputs)
                dw[tokens, slots] = grad_choice
        return dx, None, dw, None


class RadExperts(nn.Module):
    """Decode routed projections again on each forward or backward layer visit."""

    def __init__(self, provider: RadWeightProvider, prefix: str, template):
        super().__init__()
        self.provider = provider
        self.limit = template.swiglu_limit
        self.gate_up = tuple(
            provider.entry(f"{prefix}ffn_gate_up_exps.{i}.weight", template.gate_up_proj.shape[1:])
            for i in range(template.num_experts)
        )
        self.down = tuple(
            provider.entry(f"{prefix}ffn_down_exps.{i}.weight", template.down_proj.shape[1:])
            for i in range(template.num_experts)
        )

    def scratch(self):
        return self.provider.expert_scratch(self.gate_up[0], self.down[0])

    def project(self, x: Tensor, expert_id: int, scratch: tuple[Tensor, Tensor]) -> Tensor:
        for out, entry in zip(scratch, (self.gate_up[expert_id], self.down[expert_id])):
            self.provider.decode_into(out, entry, 0, entry.shape[0])
        return _expert(x, *scratch, self.limit)

    def forward(self, x: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        return _FrozenRadMoE.apply(x, indices, weights, self)
