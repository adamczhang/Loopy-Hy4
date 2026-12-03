#!/usr/bin/env python3
"""hy4-loop drift40: Gate S v2's DRIFT rule on the 40-prompt short leg, with bootstrap 95% intervals. Stdlib only,
read-only on the data. A copy of gates-v2/scripts/verdict-v2.py's DRIFT part; the rule is unchanged:

  DRIFT  the shift in the top-1/top-2 logprob gap over the shared prefix of spec off vs spec on (gates-diag dist.py's
         measure: every position 1..L of the shared prefix, both top-2 tokens of the off side in the spec side's top-5,
         no cap). The loop's p90, p99 and max must each be <= (1 + TOL) x stock's, at T=2 and T=3. Same quantile
         (v[min(k-1, int(p*k))]) and TOL = 0.10 as v2.

Added (informational, does not change PASS/FAIL):
  CI     a paired prompt-level bootstrap: draw the prompts with replacement (B = 4000, seed 40), pool both sides'
         shifts over the same draw, take the ratio; 2.5/97.5 percentiles. Prompts are the sampling unit because the
         positions of one generation are not independent. A position-level (iid) interval is printed beside it.
  tail   the three largest shifts per side with their prompt and position.
  ctl    cross-start control: the 8 original short prompts against the base gate run's greedy-short for the same case
         (identical token ids and top-5 at every position, or the first difference).

Usage:
  verdict-drift40.py                    both TPs from ../gpu-tp4 and ../gpu-tp2, then the old 10-prompt data
                                        (base runs, short + long, as v2 read it) with the same intervals
  verdict-drift40.py --tp N DIR         one TP's drift40 folder
  verdict-drift40.py --old N DIR        a gate run's folder (short + long legs, 10 prompts), for comparison
"""
import json, random, sys
from pathlib import Path

TOL = 0.10
B, SEED = 4000, 40
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
DEFAULTS = {4: HERE.parent / "gpu-tp4", 2: HERE.parent / "gpu-tp2"}
BASES = {4: OUT / "tp4-gates/gpu", 2: OUT / "loop-spec/gpu-fixed"}
CASES = ("stock-off", "stock-spec", "t2-half-off", "t2-half-spec", "t3-half-off", "t3-half-spec")
ORIG = [f"g0-{i}" for i in range(1, 6)] + [f"greedy-{i}" for i in range(1, 4)]
PASS, FAIL, NR = "PASS", "FAIL", "NOT RUN"


def comb(*xs):
    return FAIL if FAIL in xs else NR if NR in xs else PASS


def cdir(d, case):
    """The case folder (stock-off falls back to TP4's merged `stock`, as v2 does)."""
    for name in (case,) + (("stock",) if case == "stock-off" else ()):
        if (d / name).is_dir():
            return d / name
    return None


def gtokens(d, case, sets):
    p = cdir(d, case)
    rows = {}
    for s in sets:
        try:
            doc = json.loads((p / f"greedy-{s}.json").read_text())
        except Exception:
            return None
        for r in doc.get("prompts", []):
            rows[r["name"]] = r
    return rows


def failed(d):
    f = d / "failed"
    return [l for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


# ---- the v2 DRIFT measure, kept per prompt (same arithmetic as verdict-v2.py shifts())
def shifts(A, B_):
    """{prompt: [(shift, position), ...]} over the shared prefix."""
    out = {}
    for n in sorted(A):
        x, y = A[n], B_[n]
        L = 0
        while L < min(len(x["ids"]), len(y["ids"])) and x["ids"][L] == y["ids"][L]:
            L += 1
        v = []
        for i in range(1, min(L + 1, len(x["top"]), len(y["top"]))):
            tx = x["top"][i]
            t1, t2 = tx[0][0], tx[1][0]
            dy = {t[0]: t[1] for t in y["top"][i]}
            if t1 in dy and t2 in dy:
                v.append((abs((tx[0][1] - tx[1][1]) - (dy[t1] - dy[t2])), i))
        out[n] = v
    return out


def stats(v):
    v = sorted(v)
    k = len(v)
    q = lambda p: v[min(k - 1, int(p * k))]
    return {"n": k, "p90": q(.9), "p99": q(.99), "max": v[-1]}


def fmt(s):
    return f"n={s['n']} p90 {s['p90']:.3f} p99 {s['p99']:.3f} max {s['max']:.3f}"


def ratios(S, X):
    return {k: X[k] / S[k] if S[k] else float("inf") for k in ("p90", "p99", "max")}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def boot(st, lp):
    """Paired prompt bootstrap and iid position bootstrap of the loop/stock ratios: {stat: (lo, hi, lo_iid, hi_iid)}."""
    rng = random.Random(SEED)
    names = sorted(set(st) & set(lp))
    rp = {k: [] for k in ("p90", "p99", "max")}
    ri = {k: [] for k in ("p90", "p99", "max")}
    sv = [x for n in names for x, _ in st[n]]
    lv = [x for n in names for x, _ in lp[n]]
    for _ in range(B):
        draw = [rng.choice(names) for _ in names]
        a = [x for n in draw for x, _ in st[n]]
        b = [x for n in draw for x, _ in lp[n]]
        if a and b:
            for k, r in ratios(stats(a), stats(b)).items():
                rp[k].append(r)
        for k, r in ratios(stats(rng.choices(sv, k=len(sv))), stats(rng.choices(lv, k=len(lv)))).items():
            ri[k].append(r)
    return {k: (pct(rp[k], .025), pct(rp[k], .975), pct(ri[k], .025), pct(ri[k], .975)) for k in rp}


def tail(sh, m=3):
    t = sorted((x, n, i) for n, v in sh.items() for x, i in v)[-m:]
    return ", ".join(f"{x:.3f} {n}@{i}" for x, n, i in reversed(t))


def ctl(d, case, base):
    """The 8 original short prompts vs the base run's greedy-short of the same case."""
    A, Bb = gtokens(d, case, ("short",)), gtokens(base, case, ("short",)) if base and cdir(base, case) else None
    if not A or not Bb:
        return "n/a"
    diff = []
    for n in ORIG:
        x, y = A.get(n), Bb.get(n)
        if not x or not y:
            diff.append(f"{n} missing"); continue
        if x["ids"] != y["ids"] or x["top"] != y["top"]:
            i = next((j for j in range(max(len(x["ids"]), len(y["ids"])))
                      if j >= min(len(x["ids"]), len(y["ids"])) or x["ids"][j] != y["ids"][j]
                      or x["top"][j] != y["top"][j]), None)
            diff.append(f"{n}@{i}")
    return "identical 8/8" if not diff else f"{8 - len(diff)}/8 identical; differ {' '.join(diff)}"


def drift(tp, d, sets, want, base=None, label="drift40"):
    print(f"== DRIFT {label} TP{tp}: {d}")
    if not d.is_dir():
        print(f"DRIFT     TP{tp}: {NR}  no folder"); return NR
    fl = failed(d)
    G = {c: gtokens(d, c, sets) for c in CASES}
    def ok(c):
        g = G[c]
        return g is not None and len(g) == want and not [f for f in fl if f.split(":")[0] == c]
    if not (ok("stock-off") and ok("stock-spec")) or set(G["stock-off"]) != set(G["stock-spec"]):
        print(f"DRIFT     TP{tp}: {NR}  stock-off -> stock-spec: {want} prompts not there (failed: {fl or 'none'})")
        return NR
    st = shifts(G["stock-off"], G["stock-spec"])
    S = stats([x for v in st.values() for x, _ in v])
    print(f"  stock   {fmt(S)}; tolerance {TOL:.0%}; tail {tail(st)}")
    res = []
    for T in (2, 3):
        a, b = f"t{T}-half-off", f"t{T}-half-spec"
        if not (ok(a) and ok(b)) or set(G[a]) != set(G[b]) or set(G[a]) != set(st):
            res.append(NR); print(f"  T={T}     NOT RUN ({want} prompts not there in {a}/{b})"); continue
        lp = shifts(G[a], G[b])
        X = stats([x for v in lp.values() for x, _ in v])
        r = ratios(S, X)
        good = all(x <= 1 + TOL for x in r.values())
        res.append(PASS if good else FAIL)
        ci = boot(st, lp)
        print(f"  T={T}     {fmt(X)} (x{r['p90']:.2f}/x{r['p99']:.2f}/x{r['max']:.2f}) {PASS if good else FAIL}; tail {tail(lp)}")
        for k in ("p90", "p99", "max"):
            lo, hi, li, hi_ = ci[k]
            print(f"     {k:<4} x{r[k]:.2f}  95% CI by prompt [{lo:.2f}, {hi:.2f}] (holds 1.00: {'yes' if lo <= 1 <= hi else 'no'},"
                  f" holds 1.10: {'yes' if lo <= 1 + TOL <= hi else 'no'})  by position [{li:.2f}, {hi_:.2f}]")
    for c in CASES:
        if base is not None:
            print(f"  ctl {c:<13} vs {base.name}/{c}: {ctl(d, c, base)}")
    if fl:
        print(f"  driver failures: {', '.join(fl)}")
    out = comb(*res)
    print(f"DRIFT {label} TP{tp}: {out}  (T=2 {res[0]}, T=3 {res[1]})")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--tp"]:
        tp = int(a[1]); drift(tp, Path(a[2]) if a[2:] else DEFAULTS[tp], ("short",), 40, BASES[tp])
    elif a[:1] == ["--old"]:
        tp = int(a[1]); drift(tp, Path(a[2]) if a[2:] else BASES[tp], ("short", "long"), 10, None, "old 10-prompt")
    else:
        for tp in (4, 2):
            drift(tp, DEFAULTS[tp], ("short",), 40, BASES[tp])
        for tp in (4, 2):
            drift(tp, BASES[tp], ("short", "long"), 10, None, "old 10-prompt")
