"""Cross-check: the same Hy4 expert decoded from u3 (IQR-V4, u3-native/decode_probe.py's decoders) and from m350
(EXL3-V3, bit-exact against keptn's oracle). Two independent quantizations of one bf16 weight should correlate
strongly; a wrong row order on either side drops the correlation to ~0. Also tests u3's two candidate trellis orders.
usage: python3 -I xcheck_u3_m350.py U3.rad U3_PLANES.txt U3_PROBE.py NP_DIR
"""
import sys, numpy as np
U3, U3P, PROBE, NPD = sys.argv[1:5]
src = open(PROBE).read().split('\nP = {}')[0]
g = {'__name__': 'probe'}
sys.argv = ['probe', U3, U3P]
exec(compile(src, PROBE, 'exec'), g)          # defines rd/trellis_decode/affine_table_decode on the u3 file

P = {}
for ln in open(U3P):
    off, n, name = ln.split(); P.setdefault(name, []).append((int(off), int(n)))

def trellis_rev(planes, rows, cols, bits, T, L=16):
    """The other order: state_r holds code_r .. code_{r+c-1}, code_r lowest (roll the other way)."""
    (co, cn), (so, sn), (to, tn), (mo, mn), (fo, fn) = planes
    codes = g['unpack_bits'](g['rd'](co, cn, np.uint8), bits, rows * cols).reshape(rows, cols)
    scale = g['rd'](so, sn, np.float32); lut = g['rd'](to, tn, np.int8).astype(np.int64)
    cf = g['rd'](fo, fn, np.float32)
    c = -(-L // bits); runs = codes.reshape(rows // T, T, cols).astype(np.int64); st = np.zeros_like(runs)
    for i in range(c): st |= np.roll(runs, -i, axis=1) << (bits * i)
    q = lut[st & ((1 << L) - 1)].reshape(rows, cols)
    w = q * scale[:, None].astype(np.float64) * np.repeat(cf, 128)[None, :]
    return g['fwht_rows'](w.astype(np.float32))

def corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return np.corrcoef(a, b)[0, 1], np.linalg.norm(a - b) / np.linalg.norm(b)

m_gu = np.fromfile(f'{NPD}/np_blk.11.ffn_gate_up_exps.0.weight.f32', np.float32).reshape(3072, 1536)
m_dn = np.fromfile(f'{NPD}/np_blk.11.ffn_down_exps.0.weight.f32', np.float32).reshape(1536, 1536)
_, u_gu, _ = g['trellis_decode'](P['blk.11.ffn_gate_up_exps.0.weight'], 3072, 1536, 3, 128)
u_gu_rev = trellis_rev(P['blk.11.ffn_gate_up_exps.0.weight'], 3072, 1536, 3, 128)
_, u_dn, _, _ = g['affine_table_decode'](P['blk.11.ffn_down_exps.0.weight'], 1536, 1536, 4, 64)
for nm, a, b in [('gate_up e0: u3 (probe order) vs m350', u_gu, m_gu),
                 ('gate_up e0: u3 (reversed order) vs m350', u_gu_rev, m_gu),
                 ('gate_up e0 gate half', u_gu[:1536], m_gu[:1536]),
                 ('gate_up e0 up half', u_gu[1536:], m_gu[1536:]),
                 ('down e0: u3 w4nl vs m350', u_dn, m_dn),
                 ('control: u3 gate_up e0 vs m350 down e0 rows 0..1535', u_gu[:1536], m_dn)]:
    r, rel = corr(a, b)
    print(f'{nm:55s} corr {r:+.4f}  ||a-b||/||b|| {rel:.3f}')
