"""Frozen grouped MoE adapted from loopedqwen-next, Copyright 2026 Jason Titus (MIT)."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


def to_e4m3fnuz(weights: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-encode OCP E4M3 without rounding the finite values' significands.

    The FNUZ exponent bias is one higher, so unchanged finite bytes represent half
    the magnitude. OCP negative zero becomes zero, and OCP NaNs become FNUZ NaN.
    """
    if weights.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected OCP float8_e4m3fn weights")
    raw = weights.contiguous().view(torch.uint8)
    fnuz = torch.where(raw == 0x80, 0, raw)
    fnuz.masked_fill_((raw & 0x7f) == 0x7f, 0x80)
    return fnuz.view(torch.float8_e4m3fnuz), scales.float() * 2


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    return F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)


def _swiglu_backward(
    gradient: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, limit: float,
) -> torch.Tensor:
    gated = gate.clamp(max=limit)
    sigmoid = gated.sigmoid()
    d_gate = gradient * up.clamp(-limit, limit) * sigmoid * (1 + gated * (1 - sigmoid))
    d_up = gradient * gated * sigmoid
    return torch.cat((d_gate * (gate <= limit), d_up * ((up >= -limit) & (up <= limit))), dim=-1)


def dequant_fp8_block_single(
    w_fp8: torch.Tensor,  # [Out, In] float8_e4m3fn (or bf16/f32 in toy models)
    scale_inv: Optional[torch.Tensor],  # [ceil(Out/128), ceil(In/128)] float32
    dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a single expert's `[Out, In]` `[128, 128]` block-scaled FP8 weight on the fly."""
    if scale_inv is None:
        return w_fp8.to(dtype)
    out_dim, in_dim = w_fp8.shape
    wf = w_fp8.float()
    if out_dim % block_size == 0 and in_dim % block_size == 0:
        wf = wf.view(out_dim // block_size, block_size, in_dim // block_size, block_size)
        wf = wf * scale_inv.float()[:, None, :, None]
        return wf.reshape(out_dim, in_dim).to(dtype)
    s_exp = scale_inv.float().repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    return (wf * s_exp[:out_dim, :in_dim]).to(dtype)


if HAS_TRITON:

    @triton.jit
    def _fp8_block_grouped_linear_kernel(
        X_ptr,  # [M_tot, K] bf16/fp32
        W_ptr,  # [E, N, K] fp8 / bf16 (when TRANSPOSE_W=0: Y = X @ W[e].T; when TRANSPOSE_W=1: W is [E, K, N], Y = X @ W[e])
        S_ptr,  # [E, S_r, S_c] fp32 scale_inv
        Y_ptr,  # [M_tot, N] bf16/fp32
        ExpertIds_ptr,  # [NumTiles] int32
        TileTokenStart_ptr,  # [NumTiles] int32
        ExpertEnd_ptr,  # [E] int32
        N: tl.constexpr,
        K: tl.constexpr,
        S_r: tl.constexpr,
        S_c: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TRANSPOSE_W: tl.constexpr,
    ):
        tile_m = tl.program_id(0)
        tile_n = tl.program_id(1)

        exp_id = tl.load(ExpertIds_ptr + tile_m)
        if exp_id < 0:
            return
        m_start = tl.load(TileTokenStart_ptr + tile_m)
        m_end = tl.load(ExpertEnd_ptr + exp_id)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m_end
        offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_exp_base = W_ptr + exp_id.to(tl.int64) * (N * K)
        s_exp_base = S_ptr + exp_id.to(tl.int64) * (S_r * S_c)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                X_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :],
                mask=mask_m[:, None] & (offs_k[None, :] < K),
                other=0.0,
            ).to(tl.float32)

            if not TRANSPOSE_W:
                # W is [E, N, K], scale is [E, N//128, K//128]; load [BLOCK_K, BLOCK_N] = W[offs_n, offs_k].T
                w_tile = tl.load(
                    w_exp_base + offs_n[None, :].to(tl.int64) * K + offs_k[:, None],
                    mask=(offs_k[:, None] < K) & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                s_val = tl.load(s_exp_base + (tile_n * BLOCK_N // 128) * S_c + (k0 // 128))
            else:
                # W is [E, K, N], scale is [E, K//128, N//128]; load [BLOCK_K, BLOCK_N] = W[offs_k, offs_n]
                w_tile = tl.load(
                    w_exp_base + offs_k[:, None].to(tl.int64) * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                s_val = tl.load(s_exp_base + (k0 // 128) * S_c + (tile_n * BLOCK_N // 128))

            acc += tl.dot(
                x_tile.to(X_ptr.dtype.element_ty), (w_tile * s_val).to(X_ptr.dtype.element_ty),
                input_precision="ieee",
            )

        out_ptrs = Y_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
        tl.store(out_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _build_tile_schedule_sync_free(
    counts: torch.Tensor, offsets: torch.Tensor, block_m: int, m_tot: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `(expert_ids, tile_token_starts)` on GPU with zero host-device syncs when `m_tot` is given."""
    num_experts = int(counts.shape[0])
    if m_tot is not None and m_tot <= 0:
        empty = torch.empty(0, dtype=torch.int32, device=counts.device)
        return empty, empty
    num_tiles_per_exp = (counts + block_m - 1) // block_m  # [E]
    if m_tot is None:
        total_tiles = int(num_tiles_per_exp.sum().item())
        if total_tiles == 0:
            empty = torch.empty(0, dtype=torch.int32, device=counts.device)
            return empty, empty
        max_tiles = total_tiles
    else:
        max_tiles = (int(m_tot) // int(block_m)) + min(int(m_tot), num_experts)
    tile_cum = torch.cumsum(num_tiles_per_exp, dim=0, dtype=torch.int32)
    t_idx = torch.arange(max_tiles, dtype=torch.int32, device=counts.device)
    exp_ids = torch.searchsorted(tile_cum, t_idx, right=True).to(torch.int32)
    valid = exp_ids < num_experts
    safe_exp = exp_ids.clamp(max=max(0, num_experts - 1))
    tile_prefix = tile_cum - num_tiles_per_exp
    local_tile_idx = t_idx - tile_prefix[safe_exp]
    tile_starts = torch.where(valid, offsets[safe_exp] + local_tile_idx * block_m, 0)
    exp_ids = torch.where(valid, exp_ids, -1)
    return exp_ids, tile_starts


class FrozenFP8GroupedMoEFn(torch.autograd.Function):
    """Differentiable (`dx`, `d_routing_weights`) grouped MoE over frozen FP8/BF16 expert banks."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,  # [T_tok, H]
        routing_weights: torch.Tensor,  # [T_tok, K_top]
        selected_experts: torch.Tensor,  # [T_tok, K_top] int64
        gate_up_proj: torch.Tensor,  # [E, 2I, H] fp8 or bf16/f32
        gate_up_scale: Optional[torch.Tensor],  # [E, 2I//128, H//128] f32 or None
        down_proj: torch.Tensor,  # [E, H, I] fp8 or bf16/f32
        down_scale: Optional[torch.Tensor],  # [E, H//128, I//128] f32 or None
        swiglu_limit: float,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        work_dtype = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        num_tokens, hidden_dim = hidden_states.shape
        top_k = selected_experts.shape[1]
        num_experts, two_i, _ = gate_up_proj.shape
        inter_dim = two_i // 2

        flat_exp = selected_experts.reshape(-1)  # [T_tok * K_top]
        perm = torch.argsort(flat_exp, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
        sorted_tok_idx = perm // top_k
        sorted_k_idx = perm % top_k
        x_sorted = hidden_states.index_select(0, sorted_tok_idx).to(work_dtype)  # [M_tot, H]
        w_sorted = routing_weights[sorted_tok_idx, sorted_k_idx]  # [M_tot]

        counts = torch.zeros(num_experts, dtype=torch.int32, device=flat_exp.device)
        counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int32))
        end_offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        start_offsets = end_offsets - counts

        use_triton = (
            HAS_TRITON
            and hidden_states.is_cuda
            and gate_up_scale is not None
            and hidden_dim % 128 == 0
            and inter_dim % 128 == 0
        )

        m_tot = x_sorted.shape[0]
        gate_up_out = torch.empty((m_tot, two_i), dtype=work_dtype, device=hidden_states.device)

        if use_triton and m_tot > 0:
            with torch.cuda.device(hidden_states.device):
                block_m, block_n, block_k = 64, 64, 64
                exp_ids, tile_starts = _build_tile_schedule_sync_free(counts, start_offsets, block_m, m_tot=m_tot)
                n_tiles = exp_ids.shape[0]
                _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(two_i, block_n))](
                    x_sorted,
                    gate_up_proj,
                    gate_up_scale,
                    gate_up_out,
                    exp_ids,
                    tile_starts,
                    end_offsets,
                    N=two_i,
                    K=hidden_dim,
                    S_r=two_i // 128,
                    S_c=hidden_dim // 128,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    TRANSPOSE_W=False,
                )
                del x_sorted
                act_mid = torch.empty((m_tot, inter_dim), dtype=work_dtype, device=hidden_states.device)
                for r0 in range(0, m_tot, 65536):
                    r1 = min(r0 + 65536, m_tot)
                    g_c = gate_up_out[r0:r1, :inter_dim]
                    u_c = gate_up_out[r0:r1, inter_dim:]
                    act_mid[r0:r1] = _swiglu(g_c, u_c, swiglu_limit).to(work_dtype)
                if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
                    gate_up_out = torch.empty(0, dtype=work_dtype, device=hidden_states.device)
                unweighted_out = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=hidden_states.device)
                _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(hidden_dim, block_n))](
                    act_mid,
                    down_proj,
                    down_scale,
                    unweighted_out,
                    exp_ids,
                    tile_starts,
                    end_offsets,
                    N=hidden_dim,
                    K=inter_dim,
                    S_r=hidden_dim // 128,
                    S_c=inter_dim // 128,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    TRANSPOSE_W=False,
                )
                del act_mid
        else:
            unweighted_out = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=hidden_states.device)
            # CPU / non-128 fallback: iterate over non-empty slices from contiguous `counts` on host (1 tiny read of [E] ints)
            counts_cpu = counts.tolist()
            pos = 0
            for e_idx, cnt in enumerate(counts_cpu):
                if cnt == 0:
                    continue
                s0, s1 = pos, pos + cnt
                pos = s1
                w_gu = dequant_fp8_block_single(
                    gate_up_proj[e_idx],
                    gate_up_scale[e_idx] if gate_up_scale is not None else None,
                    work_dtype,
                )
                gu = F.linear(x_sorted[s0:s1], w_gu)
                gate_up_out[s0:s1] = gu
                g, u = gu.chunk(2, dim=-1)
                mid = _swiglu(g, u, swiglu_limit).to(work_dtype)
                w_dn = dequant_fp8_block_single(
                    down_proj[e_idx],
                    down_scale[e_idx] if down_scale is not None else None,
                    work_dtype,
                )
                unweighted_out[s0:s1] = F.linear(mid, w_dn)
            del x_sorted

        # Deterministic chunked FP32 K-expert reduction via `inv_perm` (< 0.25 GiB peak instead of 18.9 GiB!)
        out = torch.empty((num_tokens, hidden_dim), dtype=orig_dtype, device=hidden_states.device)
        if num_tokens > 0:
            inv_2d = inv_perm.view(num_tokens, top_k)
            for t0_red in range(0, num_tokens, 4096):
                t1_red = min(num_tokens, t0_red + 4096)
                idx_chunk = inv_2d[t0_red:t1_red].reshape(-1)
                u_chunk = unweighted_out.index_select(0, idx_chunk).float()
                w_chunk = w_sorted.index_select(0, idx_chunk).float().unsqueeze(-1)
                out[t0_red:t1_red] = (
                    (u_chunk * w_chunk).view(t1_red - t0_red, top_k, hidden_dim).sum(dim=1).to(orig_dtype)
                )

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(
                sorted_tok_idx,
                sorted_k_idx,
                inv_perm,
                w_sorted,
                counts,
                start_offsets,
                end_offsets,
                gate_up_out,
                unweighted_out if ctx.needs_input_grad[1] else torch.empty(0, device=hidden_states.device),
                gate_up_proj,
                gate_up_scale if gate_up_scale is not None else torch.empty(0, device=hidden_states.device),
                down_proj,
                down_scale if down_scale is not None else torch.empty(0, device=hidden_states.device),
            )
            ctx.swiglu_limit = swiglu_limit
            ctx.has_scales = gate_up_scale is not None
            ctx.num_tokens = num_tokens
            ctx.top_k = top_k
            ctx.orig_dtype = orig_dtype
            ctx.work_dtype = work_dtype

        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        (
            sorted_tok_idx,
            sorted_k_idx,
            inv_perm,
            w_sorted,
            counts,
            start_offsets,
            end_offsets,
            gate_up_out,
            unweighted_out,
            gate_up_proj,
            gate_up_scale_buf,
            down_proj,
            down_scale_buf,
        ) = ctx.saved_tensors

        gate_up_scale = gate_up_scale_buf if ctx.has_scales else None
        down_scale = down_scale_buf if ctx.has_scales else None
        work_dtype = ctx.work_dtype
        orig_dtype = ctx.orig_dtype
        num_experts, two_i, hidden_dim = gate_up_proj.shape
        inter_dim = two_i // 2

        dy_sorted = d_out.index_select(0, sorted_tok_idx).to(work_dtype)  # [M_tot, H]

        d_routing = None
        if ctx.needs_input_grad[1]:
            dw_flat = (dy_sorted.float() * unweighted_out.float()).sum(dim=-1)  # [M_tot]
            d_routing = torch.zeros(
                (ctx.num_tokens, ctx.top_k), dtype=w_sorted.dtype, device=d_out.device
            )
            d_routing[sorted_tok_idx, sorted_k_idx] = dw_flat.to(w_sorted.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dy_weighted = (dy_sorted.float() * w_sorted.unsqueeze(-1)).to(work_dtype)  # [M_tot, H]
            m_tot = dy_weighted.shape[0]
            d_mid = torch.empty((m_tot, inter_dim), dtype=work_dtype, device=d_out.device)
            dx_sorted = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=d_out.device)

            use_triton = (
                HAS_TRITON
                and d_out.is_cuda
                and gate_up_scale is not None
                and hidden_dim % 128 == 0
                and inter_dim % 128 == 0
            )
            if use_triton and m_tot > 0:
                with torch.cuda.device(d_out.device):
                    block_m, block_n, block_k = 64, 64, 64
                    exp_ids, tile_starts = _build_tile_schedule_sync_free(counts, start_offsets, block_m, m_tot=m_tot)
                    n_tiles = exp_ids.shape[0]
                    # d_mid = dy_weighted @ down_proj[e] (`down_proj` has shape [E, H, I], i.e. [E, K=H, N=I], TRANSPOSE_W=True!)
                    _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(inter_dim, block_n))](
                        dy_weighted,
                        down_proj,
                        down_scale,
                        d_mid,
                        exp_ids,
                        tile_starts,
                        end_offsets,
                        N=inter_dim,
                        K=hidden_dim,
                        S_r=hidden_dim // 128,
                        S_c=inter_dim // 128,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        TRANSPOSE_W=True,
                    )
                    gate, up = gate_up_out.float().chunk(2, dim=-1)
                    d_gu = _swiglu_backward(
                        d_mid.float(), gate, up, ctx.swiglu_limit,
                    ).to(work_dtype)
                    # dx_sorted = d_gu @ gate_up_proj[e] (`gate_up_proj` has shape [E, 2I, H], TRANSPOSE_W=True!)
                    _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(hidden_dim, block_n))](
                        d_gu,
                        gate_up_proj,
                        gate_up_scale,
                        dx_sorted,
                        exp_ids,
                        tile_starts,
                        end_offsets,
                        N=hidden_dim,
                        K=two_i,
                        S_r=two_i // 128,
                        S_c=hidden_dim // 128,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        TRANSPOSE_W=True,
                    )
            else:
                counts_cpu = counts.tolist()
                pos = 0
                for e_idx, cnt in enumerate(counts_cpu):
                    if cnt == 0:
                        continue
                    s0, s1 = pos, pos + cnt
                    pos = s1
                    w_dn = dequant_fp8_block_single(
                        down_proj[e_idx],
                        down_scale[e_idx] if down_scale is not None else None,
                        work_dtype,
                    )
                    dm = dy_weighted[s0:s1] @ w_dn  # [cnt, I]
                    gate, up = gate_up_out[s0:s1].float().chunk(2, dim=-1)
                    d_gu = _swiglu_backward(dm.float(), gate, up, ctx.swiglu_limit).to(work_dtype)
                    w_gu = dequant_fp8_block_single(
                        gate_up_proj[e_idx],
                        gate_up_scale[e_idx] if gate_up_scale is not None else None,
                        work_dtype,
                    )
                    dx_sorted[s0:s1] = d_gu @ w_gu

            dx = dx_sorted.float().index_select(0, inv_perm).view(ctx.num_tokens, ctx.top_k, hidden_dim).sum(dim=1).to(orig_dtype)

        return dx, d_routing, None, None, None, None, None, None


class FP8Experts(nn.Module):
    def __init__(
        self, gate_up: torch.Tensor, gate_up_scale: torch.Tensor,
        down: torch.Tensor, down_scale: torch.Tensor, swiglu_limit: float,
    ):
        super().__init__()
        self.register_buffer("gate_up", gate_up)
        self.register_buffer("gate_up_scale", gate_up_scale)
        self.register_buffer("down", down)
        self.register_buffer("down_scale", down_scale)
        self.swiglu_limit = swiglu_limit

    def forward(self, hidden_states, indices, weights):
        return FrozenFP8GroupedMoEFn.apply(
            hidden_states, weights, indices, self.gate_up, self.gate_up_scale,
            self.down, self.down_scale, self.swiglu_limit,
        )
