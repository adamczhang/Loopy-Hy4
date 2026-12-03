"""Per-layer routed-expert rates and bytes for the m-series tiers, from `rad-info -v` (header only).
Bytes = record (rows*cols*K/8) + side planes (codes, suh, svh[, suh.1]) per expert, from the exl3i layout.
usage: python3 -I budget_mseries.py TIER=rad-info-v.txt ...
"""
import sys, re, collections
pat = re.compile(r'^\s+blk\.(\d+)\.ffn_(gate_up|down)_exps\.(\d+)\.weight\s+exl3i:\S+/mad/h128/k([\d.]+)\s+(\d+)x(\d+)\s')
GiB = 2 ** 30
res = {}
for arg in sys.argv[1:]:
    tier, path = arg.split('=')
    L = collections.defaultdict(lambda: {'gate_up': collections.Counter(), 'down': collections.Counter(), 'bytes': 0})
    for ln in open(path):
        m = pat.match(ln)
        if not m: continue
        lay, kind, e, k, r, c = int(m[1]), m[2], int(m[3]), float(m[4]), int(m[5]), int(m[6])
        side = (c // 8 * 16 if kind == 'gate_up' else c) + 2 * c + 2 * r + (2 * c if kind == 'gate_up' else 0)
        L[lay][kind][k] += 1
        L[lay]['bytes'] += r * c * k / 8 + side
    res[tier] = L
tiers = list(res)
print('layer  ' + '  '.join(f'{t:>18s}' for t in tiers) + '   (gate_up K / down K; mixed if several)')
for lay in sorted(res[tiers[0]]):
    cells = []
    for t in tiers:
        d = res[t][lay]
        fk = lambda cn: '/'.join(f'{k:g}' for k, _ in sorted(cn.items()))
        cells.append(f'{fk(d["gate_up"]):>8s} / {fk(d["down"]):<7s}')
    print(f'{lay:5d}  ' + '  '.join(f'{c:>18s}' for c in cells))
print()
for t in tiers:
    tot = sum(d['bytes'] for d in res[t].values())
    core = sum(res[t][l]['bytes'] for l in range(11, 21))
    tr = sum(res[t][l]['bytes'] for l in range(11, 42))
    n = sum(sum(d['gate_up'].values()) + sum(d['down'].values()) for d in res[t].values())
    print(f'{t}: {n} expert tensors; all layers {tot / GiB:6.2f} GiB ({tot / 1e9:6.1f} GB); layers 11-41 '
          f'{tr / GiB:6.2f} GiB ({tr / 1e9:5.1f} GB); core 11-20 {core / 1e9:5.1f} GB')
