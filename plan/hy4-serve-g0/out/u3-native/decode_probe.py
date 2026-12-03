"""Desk probe: decode one u3 expert (trellis-mad gate_up, w4nl down) and one u5 / i8 trunk weight
from the u3 .rad with numpy, following the engine's host decoder (libquant/lq_grid.cpp:1196
grid_tcq_decode, core/format/encoding.cpp enc_decode_rows). Read-only; reads ~60 MB.

Plane offsets come from `rad-info --planes` (printed into planes.txt by the caller).
Checks: stored trellis table == tcq_lut_mad(A, B) regenerated; decoded values plausible.
"""
import sys, time
import numpy as np

U = sys.argv[1]
f = open(U, 'rb')

def rd(off, n, dt):
    f.seek(off); return np.frombuffer(f.read(n), dtype=dt)

def unpack_bits(buf, bits, n):
    """rad_load_bits: little-endian bit stream, code i at bit i*bits."""
    b = np.unpackbits(buf, bitorder='little')[: n * bits].reshape(n, bits)
    return (b.astype(np.uint32) << np.arange(bits, dtype=np.uint32)).sum(1).astype(np.uint32)

def lut_mad(L, a, b):
    st = np.arange(1 << L, dtype=np.uint64)
    h = (((st & 0xFFFFFF) * (a & 0xFFFFFF) + b) & 0x3F3F3F3F).astype(np.uint64)
    return ((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)).astype(np.int64) - 126

def fwht_rows(w, n=128):
    """Unnormalised FWHT on each n-block of each row (encoding.cpp:29)."""
    r, c = w.shape
    v = w.reshape(r, c // n, n).copy()
    h = 1
    while h < n:
        v = v.reshape(r, c // n, n // (2 * h), 2, h)
        a, b = v[:, :, :, 0, :].copy(), v[:, :, :, 1, :].copy()
        v[:, :, :, 0, :], v[:, :, :, 1, :] = a + b, a - b
        h *= 2
    return v.reshape(r, c)

def trellis_decode(planes, rows, cols, bits, T, L=16):
    (co, cn), (so, sn), (to, tn), (mo, mn), (fo, fn) = planes
    crow = cols * bits // 8
    codes = unpack_bits(rd(co, cn, np.uint8), bits, rows * cols).reshape(rows, cols)
    scale = rd(so, sn, np.float32)                       # one f32 a row ([1x*])
    lut = rd(to, tn, np.int8).astype(np.int64)
    a, b = rd(mo, mn, np.uint32)
    cf = rd(fo, fn, np.float32)                          # one f32 a 128 columns ([*x128])
    regen = lut_mad(L, int(a), int(b))
    assert np.array_equal(regen, lut), 'stored trellis table != mad(A,B)'
    mask, c = (1 << L) - 1, -(-L // bits)
    # state_r = (code_{r-c+1} .. code_r) packed, code_r lowest; tail-biting within each run of T rows
    runs = codes.reshape(rows // T, T, cols).astype(np.int64)
    st = np.zeros_like(runs)
    for i in range(c):                                   # code_{r-i} at bits*i
        st |= np.roll(runs, i, axis=1) << (bits * i)
    st &= mask
    q = lut[st].reshape(rows, cols)                      # exact int8-grid values (-126..126)
    w = q * scale[:, None].astype(np.float64) * np.repeat(cf, 128)[None, :]
    return q, fwht_rows(w.astype(np.float32)), (int(a), int(b))

def affine_table_decode(planes, rows, cols, bits, group):
    (co, cn), (so, sn), (s2o, s2n), (to, tn) = planes
    codes = unpack_bits(rd(co, cn, np.uint8), bits, rows * cols).reshape(rows, cols)
    e4 = rd(so, sn, np.uint8).reshape(rows, cols // group)
    s = e4m3_to_f32(e4); s2 = rd(s2o, s2n, np.float32)[0]
    table = rd(to, tn, np.float32)
    w = table[codes] * np.repeat(s, group, axis=1) * s2
    return codes, fwht_rows(w.astype(np.float32)), table, s2

def e4m3_to_f32(x):
    x = x.astype(np.int64); s = np.where(x & 0x80, -1.0, 1.0); e = (x >> 3) & 15; m = x & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    return (s * np.where((e == 15) & (m == 7), np.nan, v)).astype(np.float32)

def i8_decode(planes, rows, cols, fw):
    (co, cn), (so, sn) = planes
    q = rd(co, cn, np.int8).reshape(rows, cols).astype(np.float32)
    s = rd(so, sn, np.uint16).reshape(rows, cols // 128)
    s = (s.astype(np.uint32) << 16).view(np.float32)
    w = q * np.repeat(s, 128, axis=1)
    return fwht_rows(w) if fw else w

def stats(name, w):
    rn = np.linalg.norm(w, axis=1)
    print(f'{name:38s} shape={w.shape} mean={w.mean():+.2e} std={w.std():.3e} '
          f'absmax={np.abs(w).max():.3e} rownorm[min,med,max]=[{rn.min():.3f},{np.median(rn):.3f},{rn.max():.3f}] '
          f'finite={np.isfinite(w).all()}')

P = {}
for ln in open(sys.argv[2]):
    off, n, name = ln.split()
    P.setdefault(name, []).append((int(off), int(n)))

t = time.time()
for e in (0, 1, 511):
    q, w, ab = trellis_decode(P[f'blk.11.ffn_gate_up_exps.{e}.weight'], 3072, 1536, 3, 128)
    stats(f'gate_up_exps.{e} (u3 trellis, A,B={ab[0]:#x},{ab[1]:#x})', w)
    print(f'   int8-grid values: min {q.min()} max {q.max()}; distinct {len(np.unique(q))}; '
          f'gate rows std {w[:1536].std():.3e} vs up rows std {w[1536:].std():.3e}')
codes, w, table, s2 = affine_table_decode(P['blk.11.ffn_down_exps.0.weight'], 1536, 1536, 4, 64)
stats('down_exps.0 (u4 w4nl table, fp8 scale/64)', w)
print('   w4nl table:', np.round(table, 3).tolist(), 's2 =', s2)
q, w, _ = trellis_decode(P['blk.11.attn_q_a.weight'], 1024, 3072, 5, 256)
stats('attn_q_a (u5 trellis, T=256)', w)
w = i8_decode(P['blk.11.attn_output.weight'], 3072, 16384, True)
stats('attn_output (i8 x bf16/128, fwht128)', w)
print(f'decode wall {time.time()-t:.1f} s (numpy, CPU, one thread mostly)')
