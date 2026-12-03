"""Frozen, on-demand m350 weights and their activation-only gradients."""

from contextlib import contextmanager, nullcontext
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

    def __init__(
        self, rad: RadFile, device: torch.device, dtype: torch.dtype, *, expert_decode: str = "cpu",
        expert_stage_bytes: int | None = None,
    ):
        self.rad = rad
        self.device = device
        self.dtype = dtype
        self._expert_buffers: tuple[Tensor, Tensor] | None = None
        self._scratch_lock = Lock()
        self._grouped_buffers = None
        self._last_hits = None
        self._scratch_done = None
        self._device_experts = None
        self.decode_profile = None
        if expert_decode == "triton":
            if device.type != "cuda" or dtype != torch.bfloat16:
                raise ValueError("Triton expert decode requires a CUDA/ROCm BF16 device")
            from .rad_triton import TritonExperts

            self._device_experts = TritonExperts(device, budget_bytes=expert_stage_bytes)
        elif expert_decode != "cpu":
            raise ValueError(f"Unknown RAD expert decoder: {expert_decode}")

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
        if self._device_experts is not None and self._device_experts.contains(entry):
            self._device_experts.decode_into(out, entry, start, stop)
            return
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

    @contextmanager
    def grouped_scratch(self, bank, hits, phase):
        with self._scratch_lock:
            stream = torch.cuda.current_stream(self.device)
            if self._scratch_done is not None:
                stream.wait_event(self._scratch_done)
            if self._grouped_buffers is None:
                with torch.inference_mode(False):
                    self._grouped_buffers = tuple(
                        torch.empty((len(bank.gate_up), *entry.shape), device=self.device, dtype=self.dtype)
                        for entry in (bank.gate_up[0], bank.down[0])
                    )
            key = bank.layer, hits
            scratch = tuple(buffer[:len(hits)] for buffer in self._grouped_buffers)
            profile = self.decode_profile
            visit = profile.visit(bank.layer, phase) if profile is not None else nullcontext()
            try:
                with visit:
                    if self._last_hits != key:
                        self._last_hits = None
                        # Stage the packed banks outside the decode timing.
                        experts = self._device_experts
                        experts.lease(experts.bank_key(bank.gate_up[0]), experts.bank_key(bank.down[0]))
                        ids = torch.tensor(hits, device=self.device, dtype=torch.int32)
                        timing = profile.decode(len(hits)) if profile is not None else nullcontext()
                        with timing:
                            self._device_experts.decode_hits(bank.gate_up, bank.down, ids, scratch)
                        self._last_hits = key
                    yield scratch
            finally:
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
        with bank.scratch("forward") as scratch:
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
        with bank.scratch("backward") as scratch:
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


def _expert_routes(indices, count):
    flat = indices.flatten()
    order = torch.argsort(flat, stable=True)
    counts = torch.zeros(count + 1, device=flat.device, dtype=torch.int32)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    hits, tiles, start = [], [], 0
    for expert, size in enumerate(counts.tolist()[:-1]):
        if size:
            tiles.extend((len(hits), offset, min(offset + 16, start + size))
                         for offset in range(start, start + size, 16))
            hits.append(expert)
            start += size
    return order[:start], tuple(hits), torch.tensor(tiles, device=flat.device, dtype=torch.int32)


def _weighted_routes(x, indices, order, route_values):
    result = x.new_zeros((indices.numel(), x.shape[-1]))
    result.index_copy_(0, order, route_values)
    return result.view(*indices.shape, x.shape[-1]).sum(dim=1)


def _swiglu(gate_up, limit):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


class _GroupedRadMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices, weights, bank):
        from .rad_triton import grouped_linear

        order, hits, tiles = _expert_routes(indices, len(bank.gate_up))
        ctx.bank, ctx.hits = bank, hits
        out = torch.zeros_like(x)
        if hits:
            tokens = order // indices.shape[1]
            with bank.provider.grouped_scratch(bank, hits, "forward") as (gate, down):
                active = _swiglu(grouped_linear(x[tokens], gate, tiles), bank.limit)
                routed = grouped_linear(active, down, tiles)
            out = _weighted_routes(x, indices, order, (routed * weights.flatten()[order, None]).to(x.dtype))
        # Preserve the decoded lease across checkpoint replay when nothing has overwritten it.
        ctx.save_for_backward(x, indices, weights, order, tiles)
        return out

    @staticmethod
    def backward(ctx, gradient):
        from .rad_triton import grouped_linear

        x, indices, weights, order, tiles = ctx.saved_tensors
        bank, hits = ctx.bank, ctx.hits
        if not hits:
            return torch.zeros_like(x), None, torch.zeros_like(weights), None
        tokens = order // indices.shape[1]
        dy = gradient[tokens]
        choice = weights.flatten()[order, None]
        with bank.provider.grouped_scratch(bank, hits, "backward") as (gate, down):
            gate_up = grouped_linear(x[tokens], gate, tiles)
            da = grouped_linear((dy * choice).to(x.dtype), down, tiles, transpose=True)
            with torch.enable_grad():
                gate_up.requires_grad_()
                active = _swiglu(gate_up, bank.limit)
                dg, = torch.autograd.grad(active, gate_up, da)
            routed = grouped_linear(active.detach(), down, tiles)
            dx = grouped_linear(dg, gate, tiles, transpose=True)
        dw = torch.zeros_like(weights).flatten()
        dw.index_copy_(0, order, (dy.float() * routed.float()).sum(dim=-1).to(dw.dtype))
        return _weighted_routes(x, indices, order, dx), None, dw.view_as(weights), None


class RadExperts(nn.Module):
    """Decode routed projections again on each forward or backward layer visit."""

    def __init__(self, provider: RadWeightProvider, prefix: str, template):
        super().__init__()
        self.provider = provider
        self.limit = template.swiglu_limit
        self.layer = int(prefix.removeprefix("blk.").removesuffix("."))
        self.gate_up = tuple(
            provider.entry(f"{prefix}ffn_gate_up_exps.{i}.weight", template.gate_up_proj.shape[1:])
            for i in range(template.num_experts)
        )
        self.down = tuple(
            provider.entry(f"{prefix}ffn_down_exps.{i}.weight", template.down_proj.shape[1:])
            for i in range(template.num_experts)
        )
        staging = provider._device_experts
        if staging is not None:
            keys = staging.register(provider.rad, self.gate_up), staging.register(provider.rad, self.down)
            if staging.budget_bytes is None:
                # No budget: every bank stays resident, so stage it now, as at load in 3cf3d79. That keeps
                # the device allocation order (banks before any activations) and the first step's cost.
                staging.lease(*keys)
            # With a budget, banks are staged on the first decode of a visit (see TritonExperts.lease).

    def release(self) -> None:
        """Free this layer's staged banks (device and host copies)."""
        if self.provider._device_experts is not None:
            self.provider._device_experts.release(self.gate_up)
            self.provider._device_experts.release(self.down)

    @contextmanager
    def scratch(self, phase: str = "probe"):
        with self.provider.expert_scratch(self.gate_up[0], self.down[0]) as buffers:
            profile = self.provider.decode_profile
            if profile is None:
                yield buffers
            else:
                with profile.visit(self.layer, phase):
                    yield buffers

    def decode_pair(self, expert_id: int, scratch: tuple[Tensor, Tensor]) -> None:
        for out, entry in zip(scratch, (self.gate_up[expert_id], self.down[expert_id])):
            self.provider.decode_into(out, entry, 0, entry.shape[0])

    def project(self, x: Tensor, expert_id: int, scratch: tuple[Tensor, Tensor]) -> Tensor:
        profile = self.provider.decode_profile
        if profile is None:
            self.decode_pair(expert_id, scratch)
        else:
            with profile.decode():
                self.decode_pair(expert_id, scratch)
        return _expert(x, *scratch, self.limit)

    def forward(self, x: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        if self.provider._device_experts is not None:
            return _GroupedRadMoE.apply(x, indices, weights, self)
        return _FrozenRadMoE.apply(x, indices, weights, self)
