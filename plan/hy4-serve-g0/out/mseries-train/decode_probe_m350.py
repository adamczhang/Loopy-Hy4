"""Desk probe: decode m350 EXL3-V3 ("exl3i", codebook mad) routed experts with numpy, following keptn's host oracle
plugin/common/exl3import/common/exl3i_decode.c (exl3i_decode_tile / exl3i_decode_what_rows / decode_block) and
exl3_decode.c (exl3_pos_to_tile, exl3_had128). Read-only; reads a few MB.

usage: python3 -I decode_probe_m350.py M350.rad PLANES.txt OUTDIR
Writes OUTDIR/np_<name>.f32 for comparison with the C oracle dump (exl3i_dump).
"""
import sys, re, time
import numpy as np

RAD, PLANES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
f = open(RAD, 'rb')

def rd(off, n, dt):
    f.seek(off); return np.frombuffer(f.read(n), dtype=dt)

# ---- codebook: mad (exl3i_decode.c exl3i_mad_sum / exl3i_build_luts)
MAD_A, MAD_B = 0xD0474B, 0x2545F491
st = np.arange(65536, dtype=np.uint64)
h = (((st & 0xFFFFFF) * MAD_A + MAD_B) & 0xFFFFFFFF) & 0x3F3F3F3F
Q = ((h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)).astype(np.int64) - 126
K_INV = np.frombuffer(np.uint16(0x1EEE).tobytes(), np.float16)[0].astype(np.float32)
S4 = np.float32(4.0) * K_INV
LUT = (Q.astype(np.float32) * S4).astype(np.float64).astype(np.float16).astype(np.float32)

# ---- tile permutation (exl3_decode.c exl3_pos_to_tile)
p = np.arange(256); lane, j = p // 8, p % 8
TR = 2 * (lane % 4) + np.array([0, 1, 8, 9])[j % 4]   # k axis
TC = lane // 4 + 8 * (j // 4)                          # n axis

def mask(n):
    return sum(1 << i for i in range(16) if ((i + 1) * n) // 16 - (i * n) // 16)

def decode_what(record, rows, cols, m):
    """W_hat f32 [rows][cols] (n x k)."""
    ka, msk, nw = m // 16, mask(m % 16), m // 2
    R = 32 * nw
    d = ka + ((msk >> (np.arange(256) & 15)) & 1)
    S = np.cumsum(d)
    start = (S - 16) % R
    wi, o = start >> 5, start & 31
    W = record.reshape(rows // 16, cols // 16, nw).astype(np.uint64)
    w2 = (W[:, :, wi] << np.uint64(32)) | W[:, :, (wi + 1) % nw]
    s = ((w2 >> (48 - o).astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.int64)
    salt = (0x9E37 * ((np.arange(256) & 15) + 1)) & 0xFFFF
    s = np.where(d == 0, s ^ salt, s)
    val = LUT[s]                                        # [tn, tk, 256]
    out = np.empty((rows // 16, 16, cols // 16, 16), np.float32)   # [tn, c, tk, r]
    out[:, TC, :, TR] = val.transpose(2, 0, 1)          # position p -> (c=TC, r=TR)
    return out.reshape(rows, cols), s

def had128(x):
    """exl3_had128 along the last axis, same f32 op order."""
    sh = x.shape; v = x.reshape(-1, 128).copy(); hh = 1
    while hh < 128:
        v = v.reshape(-1, 128 // (2 * hh), 2, hh)
        a, b = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :], v[:, :, 1, :] = a + b, a - b
        hh *= 2
    v = v.reshape(-1, 128) * np.float32(0.08838834764831844055)
    return v.reshape(sh)

def decode(record, suh, svh, suh1, rows, cols, m):
    w, s = decode_what(record, rows, cols, m)
    w = had128(w)                                       # over k, each row
    su = np.tile(suh.astype(np.float32), (rows, 1))
    if suh1 is not None: su[rows // 2:] = suh1.astype(np.float32)
    w = (w * su).astype(np.float32)
    w = had128(w.reshape(rows // 128, 128, cols).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(rows, cols)
    return (w * svh.astype(np.float32)[:, None]).astype(np.float32), s

planes = {}
for ln in open(PLANES):
    off, n, name = ln.split()
    planes.setdefault(name, []).append((int(off), int(n)))

JOBS = [  # name, rows (n), cols (k), m (rate*16) from rad-info -v transform k<rate>
    ('blk.11.ffn_gate_up_exps.0.weight', 3072, 1536, 40),
    ('blk.11.ffn_down_exps.0.weight', 1536, 1536, 56),
    ('blk.30.ffn_gate_up_exps.5.weight', 3072, 1536, 56),
]
for name, rows, cols, m in JOBS:
    pl = planes[name]
    t0 = time.time()
    rec = rd(pl[1][0], pl[1][1], '<u4')
    assert rec.size == rows // 16 * cols // 16 * m // 2, (name, rec.size)
    suh = rd(pl[2][0], pl[2][1], '<f2'); svh = rd(pl[3][0], pl[3][1], '<f2')
    suh1 = rd(pl[4][0], pl[4][1], '<f2') if len(pl) == 5 else None
    w, s = decode(rec, suh, svh, suh1, rows, cols, m)
    what, _ = decode_what(rec, rows, cols, m)
    dt = time.time() - t0
    w.tofile(f'{OUT}/np_{name}.f32'); what.tofile(f'{OUT}/np_what_{name}.f32')
    q = np.rint(what / S4).astype(np.int64)
    rn = np.linalg.norm(w, axis=1)
    print(f'{name}: m={m} (K={m/16}) shape={w.shape} mean={w.mean():+.2e} std={w.std():.3e} absmax={np.abs(w).max():.3e} '
          f'rownorm[min,med,max]=[{rn.min():.3f},{np.median(rn):.3f},{rn.max():.3f}] finite={np.isfinite(w).all()} '
          f'| int8 grid q in [{q.min()},{q.max()}], distinct states {np.unique(s).size} | suh absmax {np.abs(suh.astype(np.float32)).max():.3g} '
          f'svh absmax {np.abs(svh.astype(np.float32)).max():.3g} | {dt:.2f} s')
