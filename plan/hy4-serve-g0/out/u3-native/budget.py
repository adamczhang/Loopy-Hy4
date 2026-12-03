"""Per-layer packed vs bf16 bytes from `rad-info -v` (text layers), split routed experts / Engram table / rest."""
import re, sys, collections
U = {'B':1,'KiB':2**10,'MiB':2**20,'GiB':2**30}
pat = re.compile(r'^\s+(blk\.(\d+)\.\S+|output\.weight|token_embd\.weight)\s+(\S+)\s+(\S+)\s+([\d.]+)\s+(B|KiB|MiB|GiB)\s+@')
acc = collections.defaultdict(lambda: collections.Counter())
for ln in open(sys.argv[1]):
    m = pat.match(ln)
    if not m: continue
    name, L, enc, shape, sz, u = m.groups(); b = float(sz) * U[u]
    L = int(L) if L else -1
    if L > 41: continue
    n = 1
    for d in shape.split('x'): n *= int(d)
    kind = 'exp' if '_exps.' in name else 'engram' if 'engram_table' in name else 'rest'
    acc[L][kind + '_packed'] += b; acc[L][kind + '_n'] += n
def tot(Ls, k): return sum(acc[L][k] for L in Ls)
G = 2**30
for lab, Ls in (('layers 0-10', range(0, 11)), ('layers 11-41', range(11, 42)), ('layers 11-20 (core)', range(11, 21)), ('layers 21-41', range(21, 42))):
    print(f'{lab:20s} experts packed {tot(Ls,"exp_packed")/G:6.2f} GiB (bf16 {tot(Ls,"exp_n")*2/1e9:6.1f} GB, FP8 {tot(Ls,"exp_n")/1e9:6.1f} GB) | '
          f'non-routed packed {tot(Ls,"rest_packed")/G:5.2f} GiB (bf16 {tot(Ls,"rest_n")*2/1e9:5.1f} GB) | Engram tables {tot(Ls,"engram_packed")/G:5.2f} GiB')
print(f'head (output.weight) packed {acc[-1]["rest_packed"]/G:.2f} GiB incl. token_embd; per MoE layer experts bf16 {acc[11]["exp_n"]*2/1e9:.2f} GB, packed {acc[11]["exp_packed"]/G:.3f} GiB')
