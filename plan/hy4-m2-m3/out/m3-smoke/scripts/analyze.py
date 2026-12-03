"""Summarize train logs: 50-step window means (all rows; CE per step is a row mix), resume match, T split, VRAM."""
import json, statistics as st, sys, csv
def load(p):
    return {r["step"]: r for r in (json.loads(l) for l in open(p) if l.startswith('{"step"'))}
A = load("logs/trainA.log"); B1 = load("logs/trainB1.log"); B2 = load("logs/trainB2.log")
print("steps A", len(A), "B1", len(B1), "B2", min(B2, default=None), "-", max(B2, default=None))
for lo in range(1, max(A) + 1, 50):
    w = [A[s] for s in range(lo, lo + 50) if s in A]
    print(f"A {lo:3d}-{lo+49:3d} loss {st.mean(r['loss'] for r in w):.4f} ce {st.mean(r['ce'] for r in w):.4f} "
          f"kl {st.mean(r['kl'] for r in w):.5f} s/step {st.mean(r['seconds'] for r in w):.3f} "
          f"tok/s {sum(r['tokens'] for r in w)/sum(r['seconds'] for r in w):.0f}")
for T in (2, 3):
    w = [r for r in A.values() if r["passes"] == T]
    print(f"T={T}: {len(w)} steps, mean s/step {st.mean(r['seconds'] for r in w):.3f}, tok/s {sum(r['tokens'] for r in w)/sum(r['seconds'] for r in w):.0f}")
keys = ("loss", "ce", "kl", "gate_grad_norm", "lora_grad_norm")
pre = [s for s in B1 if s <= 200]
d1 = max(abs(A[s][k] - B1[s][k]) for s in pre for k in keys)
d2 = max(abs(A[s][k] - B2[s][k]) / max(abs(A[s][k]), 1e-9) for s in B2 for k in keys)
same_T = all(A[s]["passes"] == B2[s]["passes"] for s in B2)
print(f"B1 vs A steps 1-200 max abs diff {d1:.3g}; B2 (resumed 201-{max(B2)}) vs A max rel diff {d2:.3g}; same T draw {same_T}")
print("B2 first steps:", [(s, round(B2[s]['loss'], 4), round(A[s]['loss'], 4)) for s in sorted(B2)[:3]])
rows = [r for r in csv.reader(open("logs/vram.csv")) if len(r) > 3 and r[-1].isdigit()]
print("VRAM used peak GiB (rocm-smi, card 2):", round(max(int(r[-1]) for r in rows) / 2**30, 2), "samples", len(rows))
