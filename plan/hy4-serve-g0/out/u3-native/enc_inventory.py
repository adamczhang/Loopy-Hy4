# Inventory of the u3 container's tensor encodings from `rad-info -v` output (read-only).
import re, sys, collections
U = {'B':1,'KiB':2**10,'MiB':2**20,'GiB':2**30}
pat = re.compile(r'^\s+(\S+)\s+(\S+)\s+(\S+)\s+([\d.]+)\s+(B|KiB|MiB|GiB)\s+@(\d+)')
agg = collections.defaultdict(lambda: [0,0]); grp = collections.defaultdict(lambda: [0,0])
for ln in open(sys.argv[1]):
    m = pat.match(ln)
    if not m: continue
    name, enc, shape, sz, u, off = m.groups(); b = float(sz)*U[u]
    enc = 'raw-'+enc if re.fullmatch(r'bf16|f32|i64|i32|f16|fp8_e4m3|u8', enc) else enc
    base = re.sub(r'\.\d+\.', '.*.', name); base = re.sub(r'exps\.\*\.', 'exps.E.', base)
    if name.startswith('v.'): region='vision'
    elif name.startswith('dfly.'): region='dflash'
    else:
        mm = re.match(r'blk\.(\d+)\.', name); L = int(mm.group(1)) if mm else -1
        region = 'text-0..41' if 0 <= L <= 41 else ('blk-%s'%('42+' if L>41 else 'global'))
    k=(region, enc); agg[k][0]+=1; agg[k][1]+=b
    g=(region, base.split('.weight')[0], enc); grp[g][0]+=1; grp[g][1]+=b
print('== by region x encoding (count, GiB)')
for (r,e),(c,b) in sorted(agg.items(), key=lambda x:-x[1][1]): print(f'{r:12s} {c:6d} {b/2**30:8.2f}  {e}')
print('\n== text layers 0..41 + globals by tensor kind (count, GiB, encoding)')
for (r,n,e),(c,b) in sorted(grp.items(), key=lambda x:-x[1][1]):
    if r in ('text-0..41','blk-global'): print(f'{c:6d} {b/2**30:8.3f}  {n:40s} {e[:90]}')
