"""PyTorch CPU reference for the text encodings in the Hy4 m350 container."""

from functools import lru_cache
from math import prod

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad

from .rad import BF16, E4M3, F16, F32, I8, U5, U32, RadFile, RadTensor


def _plane(
    rad: RadFile, entry: RadTensor, role: str, cols: int, rows: slice | np.ndarray = slice(None),
) -> Tensor:
    plane = entry.planes[role]
    values = rad.plane_array(entry, role).reshape(-1, cols)[rows]
    # Slice views still alias the read-only mapping. Advanced indexing already copied.
    out = torch.from_numpy(values if values.flags.writeable else values.copy())
    return out.view(torch.bfloat16) if plane.encoding.dtype == BF16 else out


def fwht128(values: Tensor, *, normalized: bool = False) -> Tensor:
    """Sylvester butterflies in the reference order, each rounded in FP32."""
    shape = values.shape
    values = values.reshape(-1, 128)
    for half in (1, 2, 4, 8, 16, 32, 64):
        first, second = values.reshape(-1, 128 // (2 * half), 2, half).unbind(dim=2)
        values = torch.stack((first + second, first - second), dim=2)
    values = values.reshape(shape)
    return values * 0.08838834764831844055 if normalized else values


@lru_cache(maxsize=1)
def _e4m3_lut() -> Tensor:
    # OCP E4M3 as rad_fp8e4m3_to_f32, including signed zero and signed canonical NaN.
    code = torch.arange(256, dtype=torch.int32)
    mantissa, exponent = code & 7, (code >> 3) & 15
    normal = ((exponent + 120) << 23) | (mantissa << 20)
    subnormal = (mantissa.float() * (2.0 ** -9)).view(torch.int32)
    bits = torch.where(exponent == 0, subnormal, normal)
    bits[(code & 127) == 127] = 0x7FC00000
    return (bits | ((code & 128) << 24)).view(torch.float32)


def _affine_kind(entry: RadTensor) -> int:
    codes, scale = entry.planes["codes"].encoding, entry.planes["scale"].encoding
    if (set(entry.planes) != {"codes", "scale"} or codes.kind != 0 or codes.block != (1, 1)
            or scale.kind != 0 or scale.dtype != BF16):
        raise ValueError(f"Unsupported m350 affine planes for {entry.name}")
    if codes.dtype == I8 and scale.block == (1, 128) and entry.encoding.transform in ("", "fwht128"):
        return I8
    if codes.dtype == E4M3 and scale.block == (1, 0) and not entry.encoding.transform:
        return E4M3
    raise ValueError(f"Unsupported m350 affine encoding for {entry.name}")


def _affine(rad: RadFile, entry: RadTensor, start: int, stop: int) -> Tensor:
    cols = entry.shape[-1]
    kind = _affine_kind(entry)
    if kind == E4M3:
        return decode_engram_rows(rad, entry, slice(start, stop))
    rows = slice(start, stop)
    groups = (cols + 127) // 128
    values = _plane(rad, entry, "codes", cols, rows).float()
    scales = _plane(rad, entry, "scale", groups, rows).float()
    values = values * scales.repeat_interleave(128, dim=-1)[:, :cols]
    return fwht128(values) if entry.encoding.transform == "fwht128" else values


def decode_engram_rows(rad: RadFile, entry: RadTensor, rows: slice | Tensor) -> Tensor:
    """Gather and decode only requested rows, including repeats and unsorted indices."""
    if entry.encoding.scheme != "affine" or _affine_kind(entry) != E4M3:
        raise ValueError(f"Expected E4M3 Engram rows for {entry.name}")
    if isinstance(rows, Tensor):
        rows = rows.cpu().numpy()
    cols = entry.shape[-1]
    codes = _plane(rad, entry, "codes", cols, rows)
    scale = _plane(rad, entry, "scale", 1, rows).float()
    return _e4m3_lut()[codes.long()] * scale


def _trellis(rad: RadFile, entry: RadTensor, start: int, stop: int) -> Tensor:
    definitions = {key: plane.encoding for key, plane in entry.planes.items()}
    table = definitions["trellis"]
    run = table.block[0]
    rows, cols = entry.shape
    if (entry.encoding.transform != "fwht128" or definitions["codes"].dtype != U5
            or definitions["scale"].dtype != F32 or definitions["scale"].block != (1, 0)
            or definitions["scale.col"].dtype != F32 or definitions["scale.col"].block != (0, 128)
            or table.dtype != I8 or table.extent != (65536, 1) or table.block[1] != 1
            or cols % 128 or run < 4):
        raise ValueError(f"Unsupported m350 trellis encoding for {entry.name}")
    run_start = start // run * run
    run_stop = min(rows, (stop + run - 1) // run * run)
    row_bytes = (cols * 5 + 7) // 8
    packed = _plane(rad, entry, "codes", row_bytes, slice(run_start, run_stop)).int()
    bit = torch.arange(cols) * 5
    byte = bit // 8
    packed = pad(packed, (0, 1))
    codes = ((packed[:, byte] | (packed[:, byte + 1] << 8)) >> (bit % 8)) & 31
    row_scales = _plane(rad, entry, "scale", 1, slice(start, stop))
    col_scales = _plane(rad, entry, "scale.col", cols // 128)
    scales = row_scales * col_scales
    table_values = _plane(rad, entry, "trellis", 1).flatten()
    # The final run can be short. Earlier runs all wrap independently at the declared boundary.
    states = []
    for group in codes.split(run):
        state = group.clone()
        for delay in (1, 2, 3):
            state |= group.roll(delay, dims=0) << (5 * delay)
        states.append(state & 65535)
    state = torch.cat(states)[start - run_start:stop - run_start]
    values = table_values[state].float() * scales.repeat_interleave(128, dim=-1)
    return fwht128(values)


@lru_cache(maxsize=1)
def _mad_lut() -> Tensor:
    state = torch.arange(65536, dtype=torch.int64)
    hashed = (state * 0xD0474B + 0x2545F491) & 0x3F3F3F3F
    q = sum((hashed >> shift) & 255 for shift in (0, 8, 16, 24)) - 126
    k_inv = torch.tensor(0x1EEE, dtype=torch.int16).view(torch.float16).float()
    return (q.float() * (4.0 * k_inv)).half().float()


@lru_cache(maxsize=1)
def _tile_order() -> Tensor:
    pos = torch.arange(256)
    lane, j = pos // 8, pos % 8
    col = 2 * (lane % 4) + torch.tensor([0, 1, 8, 9])[j % 4]
    row = lane // 4 + 8 * (j // 4)
    return (16 * row + col).argsort()


def _exl3(rad: RadFile, entry: RadTensor, start: int, stop: int) -> Tensor:
    rows, cols = entry.shape
    mode = entry.encoding.transform.removeprefix("mad/h128/k")
    if mode == entry.encoding.transform or rows % 128 or cols % 128:
        raise ValueError(f"Unsupported m350 EXL3 encoding for {entry.name}")
    rate = float(mode) * 16
    words = int(rate) // 2
    has_second = "suh.1" in entry.planes
    if (rate != 2 * words or not 1 <= words <= 64 or (has_second and rows % 256)
            or entry.planes["record"].encoding.dtype != U32
            or any(entry.planes[role].encoding.dtype != F16 for role in
                   (("suh", "svh", "suh.1") if has_second else ("suh", "svh")))):
        raise ValueError(f"Unsupported m350 EXL3 planes for {entry.name}")
    lo, hi = start // 128 * 128, (stop + 127) // 128 * 128
    record = _plane(rad, entry, "record", cols // 16 * words, slice(lo // 16, hi // 16))
    record = record.reshape(-1, cols // 16, words).long()

    position = torch.arange(256)
    lane = position % 16
    base, extra = divmod(int(rate), 16)
    width = base + ((lane + 1) * extra // 16 - lane * extra // 16)
    bit = (width.cumsum(0) - 16) % (32 * words)
    word, offset = bit // 32, bit % 32
    window = (record[..., word] << 32) | record[..., (word + 1) % words]
    state = (window >> (48 - offset)) & 65535
    state ^= torch.where(width == 0, (0x9E37 * (lane + 1)) & 65535, 0)
    tiles = _mad_lut()[state[..., _tile_order()]]
    values = tiles.reshape(-1, cols // 16, 16, 16).transpose(1, 2).reshape(-1, cols)

    values = fwht128(values, normalized=True)
    suh = _plane(rad, entry, "suh", cols).float()
    if has_second and hi > rows // 2:
        split = max(0, rows // 2 - lo)
        suh1 = _plane(rad, entry, "suh.1", cols).float()
        values[split:] *= suh1
        values[:split] *= suh
    else:
        values *= suh
    blocks = values.reshape(-1, 128, cols).transpose(1, 2)
    values = fwht128(blocks, normalized=True).transpose(1, 2).reshape(-1, cols)
    values *= _plane(rad, entry, "svh", 1, slice(lo, hi)).float()
    return values[start - lo:stop - lo]


def decode_rows(rad: RadFile, entry: RadTensor, start: int, stop: int) -> Tensor:
    """Decode [start, stop) into FP32 (or the stored integer dtype for raw metadata)."""
    rows, cols = prod(entry.shape[:-1]), entry.shape[-1]
    if not 0 <= start <= stop <= rows:
        raise ValueError(f"RAD row range outside {entry.name}: {start}:{stop}")
    scheme = entry.encoding.scheme
    if scheme == "plain" and not entry.encoding.transform:
        value = _plane(rad, entry, "codes", cols, slice(start, stop))
        return value.float() if torch.is_floating_point(value) else value
    if scheme not in {"affine", "trellis", "exl3i"}:
        raise ValueError(f"Unsupported RAD encoding {scheme} for {entry.name}")
    if start == stop:
        return torch.empty(0, cols, dtype=torch.float32)
    if scheme == "affine":
        return _affine(rad, entry, start, stop)
    if scheme == "trellis":
        return _trellis(rad, entry, start, stop)
    return _exl3(rad, entry, start, stop)
