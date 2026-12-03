"""Does the decoded u3 expert have real-weight structure? A wrong trellis state order yields hash noise,
which after the inverse FWHT has flat column norms and Gaussian kurtosis. Compare the engine-order decode
with a deliberately wrong order (states built in the opposite row direction)."""
import sys, numpy as np
sys.argv = sys.argv[:3]; import importlib.util as iu
spec = iu.spec_from_file_location('p', 'decode_probe.py'); src = open('decode_probe.py').read().split('\nP = {}')[0]
ns = {}; exec(compile(src, 'decode_probe.py', 'exec'), ns)
P = {}
for ln in open(sys.argv[2]):
    o, n, name = ln.split(); P.setdefault(name, []).append((int(o), int(n)))
def metrics(w):
    cn = np.linalg.norm(w, axis=0); x = w.ravel(); k = ((x - x.mean())**4).mean() / x.var()**2
    return cn.std() / cn.mean(), k
pl = P['blk.11.ffn_gate_up_exps.0.weight']
q, w, _ = ns['trellis_decode'](pl, 3072, 1536, 3, 128)
print('engine order : colnorm CV %.3f  kurtosis %.2f' % metrics(w))
roll = np.roll
ns['np'].roll = lambda a, i, axis: roll(a, -i, axis=axis)   # wrong direction
q2, w2, _ = ns['trellis_decode'](pl, 3072, 1536, 3, 128)
ns['np'].roll = roll
print('wrong order  : colnorm CV %.3f  kurtosis %.2f' % metrics(w2))
g = np.random.default_rng(0).standard_normal(w.shape).astype(np.float32)
print('gaussian ref : colnorm CV %.3f  kurtosis %.2f' % metrics(g))
