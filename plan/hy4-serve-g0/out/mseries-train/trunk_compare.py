"""Is the m350 trunk the u3 trunk? (1) every non-routed-expert tensor: same encoding string and size in `rad-info -v`;
(2) sha256 of the plane bytes of sampled layers' trunk tensors in both files (engram tables: first and last 4 MiB).
usage: python3 -I trunk_compare.py U3_V.txt M_V.txt U3.rad M.rad U3_PLANES.txt M_PLANES.txt
"""
import sys, re, hashlib
U3V, MV, U3, M, U3P, MP = sys.argv[1:7]
pat = re.compile(r'^\s+(\S+\.weight|\S+)\s+(\S+)\s+(\S+)\s+([\d.]+)\s+(B|KiB|MiB|GiB)\s+@(\d+)')
def entries(path):
    d = {}
    for ln in open(path):
        m = pat.match(ln)
        if m: d[m.group(1)] = (m.group(2), m.group(3), m.group(4) + m.group(5))
    return d
a, b = entries(U3V), entries(MV)
trunk = [n for n in a if '_exps.' not in n]
diff = [n for n in trunk if a[n] != b.get(n)]
only_m = [n for n in b if '_exps.' not in n and n not in a]
print(f'non-expert tensors in u3: {len(trunk)}; same encoding+shape+size in m350: {len(trunk) - len(diff)}; '
      f'differ/missing: {len(diff)}; m350-only: {len(only_m)}')
for n in diff[:10]: print('  DIFF', n, a[n], b.get(n))
for n in only_m[:10]: print('  M-ONLY', n, b[n])

def planes(path):
    d = {}
    for ln in open(path):
        off, n, name = ln.split(); d.setdefault(name, []).append((int(off), int(n)))
    return d
pa, pb = planes(U3P), planes(MP)
fa, fb = open(U3, 'rb'), open(M, 'rb')
def h(f, pl, eng):
    s = hashlib.sha256(); tot = 0
    for off, n in pl:
        spans = [(off, min(n, 4 << 20)), (off + max(0, n - (4 << 20)), min(n, 4 << 20))] if eng else [(off, n)]
        for o, k in spans:
            f.seek(o); s.update(f.read(k)); tot += k
    return s.hexdigest()[:16], tot
same = nd = 0; rb = 0
for name in sorted(set(pa) & set(pb)):
    if '_exps.' in name: continue
    ha, ta = h(fa, pa[name], 'engram_table' in name); hb, tb = h(fb, pb[name], 'engram_table' in name)
    rb += ta + tb
    if ha == hb: same += 1
    else: nd += 1; print('  BYTES DIFFER', name, ha, hb)
print(f'sampled trunk tensors hashed: {same + nd}; byte-identical: {same}; differ: {nd}; bytes read {rb / 2**20:.0f} MiB')
