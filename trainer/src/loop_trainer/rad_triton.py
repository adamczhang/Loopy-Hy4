"""Device decode for m350 routed experts. The resident trunk uses the CPU reader."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from .rad import F16, U32, RadFile, RadTensor
from .rad_decode import _mad_lut, _tile_order


@triton.jit
def _butterfly(values, HALF: tl.constexpr):
    grouped = tl.reshape(values, (128, 128 // (2 * HALF), 2, HALF))
    first, second = tl.split(tl.permute(grouped, (0, 1, 3, 2)))
    paired = tl.join(first + second, first - second)
    return tl.reshape(tl.permute(paired, (0, 1, 3, 2)), (128, 128))


@triton.jit
def _fwht_last(values):
    for step in tl.static_range(7):
        values = _butterfly(values, 1 << step)
    return values * 0.08838834764831844055


@triton.jit
def _decode_tile(
    record, suh, suh1, svh, lut, bits, out, first, stop,
    row_block, col_block, rows, cols: tl.constexpr, words,
):
    # Each program owns an entire H128 × H128 block, including any rows cropped on store.
    row = (first // 128 + row_block) * 128 + tl.arange(0, 128)
    col = col_block * 128 + tl.arange(0, 128)
    tile = (row[:, None] // 16 * (cols // 16) + col[None, :] // 16) * words
    bit = tl.load(bits + (row[:, None] % 16) * 16 + col[None, :] % 16)
    word, offset = bit // 32, bit % 32
    hi = tl.load(record + tile + word).to(tl.uint32)
    lo = tl.load(record + tile + tl.where(word + 1 == words, 0, word + 1)).to(tl.uint32)
    # Only state windows with offset > 16 need bits from the next word.
    left = hi >> tl.maximum(16 - offset, 0)
    right = (hi << tl.maximum(offset - 16, 0)) | (lo >> tl.minimum(48 - offset, 31))
    state = tl.where(offset <= 16, left, right) & 65535

    values = _fwht_last(tl.load(lut + state))
    scale = tl.load(suh + col).to(tl.float32)
    other = tl.load(suh1 + col).to(tl.float32)
    scaled = values * tl.where(row[:, None] < rows // 2, scale[None, :], other[None, :])
    values = tl.trans(_fwht_last(tl.trans(scaled)))
    values = values * tl.load(svh + row).to(tl.float32)[:, None]
    if out.dtype.element_ty == tl.bfloat16:
        # Round finite m350 values to nearest-even at the only narrowing boundary. Integer
        # rounding does not keep NaN (torch does); m350 decodes are finite, and the device test
        # asserts every BF16 output is finite.
        raw = values.to(tl.uint32, bitcast=True)
        rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) >> 16
        values = rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(out + (row[:, None] - first) * cols + col[None, :], values,
             (row[:, None] >= first) & (row[:, None] < stop))


@triton.jit
def _decode_mad(
    record, suh, suh1, svh, lut, bits, out, first, stop,
    ROWS: tl.constexpr, COLS: tl.constexpr, WORDS: tl.constexpr, SPLIT: tl.constexpr,
):
    _decode_tile(record, suh, suh1 if SPLIT else suh, svh, lut, bits, out, first, stop,
                 tl.program_id(0), tl.program_id(1), ROWS, COLS, WORDS)


@triton.jit
def _decode_hit_pairs(gr, gu, gu2, gv, dr, du, dv, lut, gb, db, hits, gout, dout,
                      G: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                      GW: tl.constexpr, DW: tl.constexpr):
    hit = tl.program_id(2)
    expert = tl.load(hits + hit)
    tile = tl.program_id(0)
    # Select the projection before the butterfly so the two projections share one LDS path.
    gate = tile < G // 128
    rows = tl.where(gate, G, D)
    words = tl.where(gate, GW, DW)
    row = tl.where(gate, tile, tile - G // 128)
    record = tl.where(gate, gr + expert * (G * K // 256 * GW), dr + expert * (D * K // 256 * DW))
    suh = tl.where(gate, gu, du) + expert * K
    suh1 = tl.where(gate, gu2, du) + expert * K
    svh = tl.where(gate, gv + expert * G, dv + expert * D)
    bits = tl.where(gate, gb, db)
    out = tl.where(gate, gout + hit.to(tl.int64) * (G * K), dout + hit.to(tl.int64) * (D * K))
    _decode_tile(record, suh, suh1, svh, lut, bits, out, 0, rows, row, tl.program_id(1), rows, K, words)


@triton.jit
def _grouped_gemm(x, w, specs, out, N: tl.constexpr, K: tl.constexpr,
                  TRANSPOSE: tl.constexpr, M: tl.constexpr = 16, B: tl.constexpr = 64,
                  C: tl.constexpr = 64):
    tile = tl.program_id(0) * 3
    expert = tl.load(specs + tile)
    start = tl.load(specs + tile + 1)
    stop = tl.load(specs + tile + 2)
    m = start + tl.arange(0, M)
    n = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, C)
    wp = w + expert.to(tl.int64) * (N * K)
    acc = tl.zeros((M, B), tl.float32)
    for block in range(K // C):
        inner = block * C + k
        a = tl.load(x + m[:, None] * K + inner[None, :], m[:, None] < stop, 0)
        if TRANSPOSE:
            b = tl.load(wp + inner[:, None] * N + n[None, :])
        else:
            b = tl.load(wp + n[None, :] * K + inner[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(out + m[:, None] * N + n[None, :], acc, m[:, None] < stop)


def grouped_linear(x: Tensor, weights: Tensor, tiles: Tensor, *, transpose: bool = False) -> Tensor:
    n, k = weights.shape[-2:]
    if transpose:
        n, k = k, n
    out = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)
    _grouped_gemm[(tiles.shape[0], n // 64)](x.contiguous(), weights, tiles, out, n, k, transpose, num_warps=4)
    return out


_EXPERT_RATES = {False: (24, 28, 36), True: (20, 28, 32)}


def _layout(entry: RadTensor) -> tuple[int, bool]:
    rows, cols = entry.shape
    split = "suh.1" in entry.planes
    transform = entry.encoding.transform
    prefix = "mad/h128/k"
    nwords = int(float(transform[len(prefix):]) * 8) if transform.startswith(prefix) else 0
    scales = {"suh", "svh", "suh.1"} if split else {"suh", "svh"}
    if (entry.encoding.scheme != "exl3i" or nwords not in _EXPERT_RATES[split]
            or float(transform[len(prefix):]) * 8 != nwords
            or rows % (256 if split else 128) or cols % 128
            or not (scales | {"record"}).issubset(entry.planes)
            or entry.planes["record"].encoding.dtype != U32
            or any(entry.planes[role].encoding.dtype != F16 for role in scales)):
        raise ValueError(f"Unsupported m350 device encoding for {entry.name}: {transform}")
    return nwords, split


def _bit_offsets(words: int) -> Tensor:
    # The lane order is converted from the wire layout before building the H128 block.
    lane = torch.arange(256) % 16
    base, extra = divmod(2 * words, 16)
    widths = base + ((lane + 1) * extra // 16 - lane * extra // 16)
    return (((widths.cumsum(0) - 16) % (32 * words))[_tile_order()]).int()


@dataclass(frozen=True)
class PackedExpert:
    words: int
    split: bool
    record: Tensor
    suh: Tensor
    svh: Tensor
    second: Tensor


class TritonExperts:
    def __init__(self, device: torch.device):
        self.device = device
        self._lut = _mad_lut().to(device)
        self._bits = {words: _bit_offsets(words).to(device)
                      for words in sorted(set().union(*_EXPERT_RATES.values()))}
        self._entries: dict[str, PackedExpert] = {}
        self._groups: dict[str, PackedExpert] = {}

    def stage(self, rad: RadFile, entries: tuple[RadTensor, ...]) -> None:
        """Keep each layer/projection/rate group packed in device memory."""
        groups = defaultdict(list)
        for entry in entries:
            groups[_layout(entry), entry.shape].append(entry)
        for ((words, split), (rows, cols)), group in groups.items():
            roles = ["record", "suh", "svh"] + (["suh.1"] if split else [])
            sizes = [rows // 16 * (cols // 16) * words, cols, rows] + ([cols] if split else [])
            types = [torch.int32] + [torch.float16] * (len(roles) - 1)
            planes = [torch.empty((len(group), size), device=self.device, dtype=dtype)
                      for size, dtype in zip(sizes, types)]
            for role, plane in zip(roles, planes):
                for start in range(0, len(group), 16):
                    batch = group[start:start + 16]
                    # Reinterpret U32 records as I32 on the host. The kernel reads unsigned bits.
                    host = np.stack([rad.plane_array(entry, role) for entry in batch])
                    if role == "record":
                        host = host.view(np.int32)
                    plane[start:start + len(batch)].copy_(torch.from_numpy(host))
            self._groups[group[0].name] = PackedExpert(
                words, split, planes[0], planes[1], planes[2], planes[3] if split else planes[1],
            )
            for i, entry in enumerate(group):
                record, suh, svh = (plane[i] for plane in planes[:3])
                second = planes[3][i] if split else suh
                self._entries[entry.name] = PackedExpert(words, split, record, suh, svh, second)

    def release(self, entries: tuple[RadTensor, ...]) -> None:
        for entry in entries:
            self._entries.pop(entry.name, None)
            self._groups.pop(entry.name, None)

    def contains(self, entry: RadTensor) -> bool:
        return entry.name in self._entries

    def decode_hits(self, gate_entries, down_entries, hits, out):
        gate = self._groups[gate_entries[0].name]
        down = self._groups[down_entries[0].name]
        g, k = gate_entries[0].shape
        d, down_k = down_entries[0].shape
        if (gate.record.shape[0] != len(gate_entries) or down.record.shape[0] != len(down_entries)
                or not gate.split or down.split or down_k != k):
            raise ValueError("Expected a single packed rate per m350 projection and layer")
        with torch.cuda.device(out[0].device):
            _decode_hit_pairs[((g + d) // 128, k // 128, hits.numel())](
                gate.record, gate.suh, gate.second, gate.svh, down.record, down.suh, down.svh,
                self._lut, self._bits[gate.words], self._bits[down.words], hits, *out,
                g, d, k, gate.words, down.words, enable_fp_fusion=False, num_warps=8,
            )

    def decode_into(self, out: Tensor, entry: RadTensor, start: int, stop: int) -> None:
        rows, cols = entry.shape
        if (not 0 <= start <= stop <= rows or out.shape != (stop - start, cols)
                or not out.is_contiguous() or out.device != self._lut.device
                or out.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError(f"Invalid device output or row range for {entry.name}: {start}:{stop}")
        if start == stop:
            return
        packed = self._entries[entry.name]
        grid = (triton.cdiv(stop, 128) - start // 128, cols // 128)
        with torch.cuda.device(out.device):
            _decode_mad[grid](
                packed.record, packed.suh, packed.second, packed.svh, self._lut,
                self._bits[packed.words], out, start, stop,
                rows, cols, packed.words, packed.split, enable_fp_fusion=False, num_warps=8,
            )
