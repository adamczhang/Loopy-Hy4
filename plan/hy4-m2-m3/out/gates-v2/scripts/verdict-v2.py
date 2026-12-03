#!/usr/bin/env python3
"""hy4-loop: revised Gate S verdict (v2, gates-v2 2026-12-03). PROPOSED by the PM; the owner approves it before it
replaces verdict-spec.py / verdict-tp4-spec.py, which stay as they are. Stdlib only, read-only on the data.

Usage:
  verdict-v2.py                       both TPs from the default folders (base run + gates-v2 follow-up, if present)
  verdict-v2.py --tp N BASE [FU ...]  one TP; a case is read from the LAST folder that has it (case-level, so a
                                      follow-up's complete case replaces the base's; never mixed file by file)

Rules (each prints PASS / FAIL / NOT RUN; a missing artifact is NOT RUN, never FAIL; any NOT RUN in a required item
makes the TP INCOMPLETE):
  (A)       unchanged from v1: stock-spec -> off-spec, t1-spec, t1-controls-spec and t1-controls-spec -> t2-zero-spec
            are 4/4 greedy and 5/5 traces, the t2-zero-spec loop line, no driver failure in those cases.
  ROLLBACK  (hard) t{2,3}-half-spec vs t{2,3}-half-sabotage: identical token ids and every top-5 (token, logprob),
            every position, 10/10 prompts, short and long. The sabotage case must be a real rejection storm
            (acceptance < 0.1 over > 100 drafts), or identity proves nothing. Any difference = FAIL.
  DRIFT     the shift in the top-1/top-2 logprob gap over the shared prefix (gates-diag/scripts/dist.py, no cap):
            the loop's spec-off -> spec-on p90, p99 and max each <= (1 + TOL) x stock's off -> spec, at T=2 and T=3.
  REFEED    per set (short, long) the loop's misses <= max(stock-spec's, t1-controls-spec's), and every miss margin
            <= the tie. The tie = max(stock-spec + t1-controls-spec refeed miss margins, p99 of stock's off -> spec
            gap shift at near ties (off gap < NEAR)); needs stock-spec's short refeed and >= MIN_N near-tie samples.
  LONG      every DFly2 case's long leg speculated (drafts > 0); acceptance like for like (the same window: the
            1-client tput window and the long leg) within ACC_TOL of stock-spec's, for T=2 and T=3.
  DET       carried from v1: stock-spec, t2-half-spec, t3-half-spec determinism (5 prompts x2).
  DRIVER    no driver failure in a required (B) case.
"""
import hashlib, json, struct, sys
from pathlib import Path

TOL = 0.10        # DRIFT: relative tolerance over stock (see gpu-check.md for the justification)
NEAR = 1.0        # REFEED: near tie = the spec-off gap between the top two tokens < 1 nat
MIN_N = 50        # REFEED: at least this many near-tie samples on stock
ACC_TOL = 0.10    # LONG: acceptance within 0.1 of stock's, same window
OUT = Path(__file__).resolve().parents[2]
DEFAULTS = {2: [OUT / "loop-spec/gpu-fixed", OUT / "gates-v2/gpu-tp2"],
            4: [OUT / "tp4-gates/gpu", OUT / "gates-v2/gpu-tp4"]}
PASS, FAIL, NR = "PASS", "FAIL", "NOT RUN"


def comb(*xs):
    return FAIL if FAIL in xs else NR if NR in xs else PASS


def jload(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


# Copied from keptn-port/scripts/verdict-keptn.py (unchanged logic).
def greedy(d):
    doc = json.loads((d / "code000-probe.json").read_text())
    ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    assert len(ph["texts"]) == 4 and all(r["gen"] > 0 for r in ph["texts"])
    return [r["sha256"] for r in ph["texts"]]


def trace(d, rep):
    fps = []
    for i in range(1, 6):
        row = json.loads((d / f"p{rep}-{i}.json").read_text())
        c = row["choices"][0]
        toks = [[t["token"], struct.pack("!d", t["logprob"]).hex()] for t in c["logprobs"]["content"]]
        assert c["finish_reason"] and toks
        fps.append(hashlib.sha256(json.dumps([c["message"]["content"], c["finish_reason"], toks,
                                              row["usage"]["completion_tokens"]], ensure_ascii=False).encode()).hexdigest())
    return fps


class Run:
    def __init__(self, tp, dirs):
        self.tp, self.dirs = tp, [Path(d) for d in dirs if Path(d).is_dir()]
        self.failed = {}
        for d in self.dirs:
            f = d / "failed"
            self.failed[d] = [l for l in f.read_text().splitlines() if l.strip()] if f.exists() else []

    def cdir(self, case):
        """The case folder from the last folder that has it (stock-off falls back to TP4's merged `stock`)."""
        for name in (case,) + (("stock",) if case == "stock-off" else ()):
            for d in reversed(self.dirs):
                if (d / name).is_dir():
                    return d / name
        return None

    def case_failed(self, case):
        p = self.cdir(case)
        if p is None:
            return []
        return [f for f in self.failed[p.parent] if f.split(":")[0] in (case, p.name)]

    def accept(self, case, label):
        p = self.cdir(case)
        for l in ((p / "steps.log").read_text().splitlines() if p and (p / "steps.log").exists() else []):
            if l.startswith('{"from"'):
                r = json.loads(l)
                if r["from"] == label:
                    return r
        return None

    def gtokens(self, case):
        """{prompt name: row} from greedy-short/long, or None if either file is missing."""
        p = self.cdir(case)
        rows = {}
        for s in ("short", "long"):
            d = jload(p / f"greedy-{s}.json") if p else None
            if not d:
                return None
            for r in d.get("prompts", []):
                rows[r["name"]] = r
        return rows

    def refeed(self, case, s):
        for c in (case, case + "-fu"):
            p = self.cdir(c)
            d = jload(p / f"refeed-{s}.json") if p else None
            if d:
                return d["summary"], p
        return None, None


def say(tp, rule, status, text):
    print(f"{rule:<9} TP{tp}: {status:<7} {text}")
    return status


# ---- (A) unchanged
def rule_a(R):
    lines, sts = [], []
    for name, a, b in (("off-spec", "stock-spec", "off-spec"), ("t1-spec", "stock-spec", "t1-spec"),
                       ("t1-controls-spec", "stock-spec", "t1-controls-spec"),
                       ("t2-zero-spec", "t1-controls-spec", "t2-zero-spec")):
        pa, pb = R.cdir(a), R.cdir(b)
        try:
            m = (sum(x == y for x, y in zip(greedy(pa), greedy(pb))), sum(x == y for x, y in zip(trace(pa, 1), trace(pb, 1))))
            sts.append(PASS if m == (4, 5) else FAIL); lines.append(f"{name} {m[0]}/4,{m[1]}/5")
        except Exception:
            sts.append(NR); lines.append(f"{name} NOT RUN")
    p = R.cdir("t2-zero-spec")
    ll = (p / "loopline.txt").read_text() if p and (p / "loopline.txt").exists() else None
    sts.append(NR if ll is None else PASS if "Hy4 loop: layers 11-20, 2 passes, block, damping 0" in ll else FAIL)
    lines.append(f"loop line {'NOT RUN' if ll is None else 'present' if sts[-1] == PASS else 'MISSING'}")
    bad = sum((R.case_failed(c) for c in ("stock-spec", "off-spec", "t1-spec", "t1-controls-spec", "t2-zero-spec")), [])
    if bad:
        sts.append(FAIL); lines.append(f"driver failures {bad}")
    return say(R.tp, "(A)", comb(*sts), "; ".join(lines))


# ---- ROLLBACK
def storm(R, case):
    r = R.accept(case, "start")
    if not r or r["acceptance"] is None:
        return NR, "storm NOT RUN"
    ok = r["acceptance"] < 0.1 and r["draft_tokens"] > 100
    return (PASS if ok else FAIL), f"storm {int(r['draft_tokens'])} drafts acc {r['acceptance']}"


def bitident(R, a, b):
    """(status, text): ids and every top-5 (id, logprob) equal at every position of every prompt."""
    A, B = R.gtokens(a), R.gtokens(b)
    if A is None or B is None:
        return NR, f"{a if A is None else b} greedy NOT RUN"
    names = sorted(set(A) | set(B))
    if len(names) != 10 or set(A) != set(B):
        return NR, f"prompt sets differ or incomplete ({len(set(A) & set(B))} shared of {len(names)})"
    diff, pos = [], 0
    for n in names:
        x, y = A[n], B[n]
        pos += len(x["ids"])
        if x["ids"] != y["ids"] or x["top"] != y["top"]:
            k = next((i for i in range(min(len(x["top"]), len(y["top"])))
                      if x["ids"][i:i + 1] != y["ids"][i:i + 1] or x["top"][i] != y["top"][i]), None)
            diff.append(f"{n}@{k}")
    return (FAIL, f"DIFFERENT in {len(diff)}/10: {' '.join(diff)}") if diff else (PASS, f"10/10 prompts, {pos} positions identical")


def same_build(R, a, b):
    """Same .home-spec / .home-stock hyv4flash.so in the folders the two cases came from (cross-run comparisons)."""
    pa, pb = R.cdir(a), R.cdir(b)
    if not pa or not pb or pa.parent == pb.parent:
        return True, ""
    def shas(d):
        f = d / "so.sha256"
        return {l.split()[1]: l.split()[0] for l in f.read_text().splitlines() if len(l.split()) == 2} if f.exists() else {}
    sa, sb = shas(pa.parent), shas(pb.parent)
    keys = [k for k in sa if k in sb and k.endswith("hyv4flash.so") and (".home-spec/" in k or ".home-stock/" in k)]
    ok = bool(keys) and all(sa[k] == sb[k] for k in keys)
    return ok, f"cross-run ({pa.parent.name} vs {pb.parent.name}): .so {'same' if ok else 'DIFFERENT or unrecorded'}"


def rule_rollback(R):
    sts, parts = [], []
    for T in (2, 3):
        sp, sb = f"t{T}-half-spec", f"t{T}-half-sabotage"
        s1, t1 = storm(R, sb)
        s2, t2 = bitident(R, sp, sb)
        okb, tb = same_build(R, sp, sb)
        if not okb:
            s2 = NR  # different builds: the comparison is not like for like
        sts += [s1, s2]
        parts.append(f"T={T}: {comb(s1, s2)} ({t2}; {t1}{'; ' + tb if tb else ''})")
    # Cross-start control: the follow-up's stock-spec-fu greedy-short must equal the base stock-spec's.
    a, b = R.cdir("stock-spec"), R.cdir("stock-spec-fu")
    if a and b:
        x, y = jload(a / "greedy-short.json"), jload(b / "greedy-short.json")
        ok = x is not None and y is not None and x["prompts"] == y["prompts"]
        parts.append(f"cross-start control stock-spec vs stock-spec-fu short: {'identical' if ok else 'DIFFERENT'}"
                     + ("" if ok else " (a cross-run rollback difference may be restart drift: rerun the spec case "
                                      "in the follow-up session before calling it a defect)"))
    st, tt = bitident(R, "stock-spec", "stock-sabotage")
    parts.append(f"stock control (informational): {st} {tt}")
    say(R.tp, "ROLLBACK", comb(*sts), parts[0])
    for p in parts[1:]:
        print(" " * 24 + p)
    return comb(*sts)


# ---- DRIFT (dist.py, all positions)
def shifts(R, a, b, gmax=float("inf")):
    A, B = R.gtokens(a), R.gtokens(b)
    if A is None or B is None or len(set(A) & set(B)) != 10:
        return None
    v = []
    for n in sorted(A):
        x, y = A[n], B[n]
        L = 0
        while L < min(len(x["ids"]), len(y["ids"])) and x["ids"][L] == y["ids"][L]:
            L += 1
        for i in range(1, min(L + 1, len(x["top"]), len(y["top"]))):
            tx = x["top"][i]
            t1, t2 = tx[0][0], tx[1][0]
            dy = {t[0]: t[1] for t in y["top"][i]}
            if t1 in dy and t2 in dy and tx[0][1] - tx[1][1] < gmax:
                v.append(abs((tx[0][1] - tx[1][1]) - (dy[t1] - dy[t2])))
    return sorted(v)


def stats(v):
    k = len(v)
    q = lambda p: v[min(k - 1, int(p * k))]
    return {"n": k, "p90": q(.9), "p99": q(.99), "max": v[-1]}


def fmt(s):
    return f"n={s['n']} p90 {s['p90']:.3f} p99 {s['p99']:.3f} max {s['max']:.3f}"


def rule_drift(R):
    st = shifts(R, "stock-off", "stock-spec")
    if not st:
        return say(R.tp, "DRIFT", NR, "stock-off -> stock-spec greedy NOT RUN")
    S = stats(st)
    sts, parts = [], [f"stock {fmt(S)}; tolerance {TOL:.0%}"]
    for T in (2, 3):
        v = shifts(R, f"t{T}-half-off", f"t{T}-half-spec")
        if not v:
            sts.append(NR); parts.append(f"T={T} NOT RUN"); continue
        X = stats(v)
        ratio = {k: X[k] / S[k] if S[k] else float("inf") for k in ("p90", "p99", "max")}
        ok = all(r <= 1 + TOL for r in ratio.values())
        sts.append(PASS if ok else FAIL)
        parts.append(f"T={T} {fmt(X)} (x{ratio['p90']:.2f}/x{ratio['p99']:.2f}/x{ratio['max']:.2f}){'' if ok else ' FAIL'}")
    return say(R.tp, "DRIFT", comb(*sts), " | ".join(parts))


# ---- REFEED
def rmargin(m):
    xs = [x for x in (m.get("margin_clean"), m.get("margin_gen")) if x is not None]
    return max(xs) if len(xs) == 2 else None


def refeed_tie(R):
    ms, src = [], []
    for c in ("t1-controls-spec", "stock-spec"):
        for s in ("short", "long"):
            r, _ = R.refeed(c, s)
            if r:
                ms += [rmargin(m) for m in r["misses"] if rmargin(m) is not None]
                src.append(f"{c} {s}")
    near = shifts(R, "stock-off", "stock-spec", NEAR)
    if not R.refeed("stock-spec", "short")[0]:
        return None, "stock-spec short refeed NOT RUN (the follow-up's stock-spec-fu runs it)"
    if not near or len(near) < MIN_N:
        return None, f"stock near-tie samples {0 if not near else len(near)} < {MIN_N}"
    p99 = stats(near)["p99"]
    tie = max([0.05, p99] + ms)
    return tie, (f"tie {tie:.3f} = max(stock near-tie (gap < {NEAR}) shift p99 {p99:.3f} over n={len(near)}, "
                 f"{len(ms)} reference miss margins {[round(m, 3) for m in ms]})")


def rule_refeed(R, informational=()):
    tie, tt = refeed_tie(R)
    sts, parts = [], [tt]
    for case in ("t2-half-spec", "t3-half-spec") + tuple(informational):
        for s in ("short", "long"):
            r, _ = R.refeed(case, s)
            refs = {c: R.refeed(c, s)[0] for c in ("stock-spec", "t1-controls-spec")}
            if not r or not all(refs.values()) or tie is None:
                miss = [k for k, v in {case: r, **refs}.items() if not v]
                st = NR
                parts.append(f"{case} {s} NOT RUN ({', '.join(miss) or 'tie'})")
            else:
                lim = max(v["checks"] - v["agree"] for v in refs.values())
                n = r["checks"] - r["agree"]
                bad = [m for m in r["misses"] if rmargin(m) is None or rmargin(m) > tie]
                st = PASS if n <= lim and not bad else FAIL
                parts.append(f"{case} {s} {n} miss (ref max {lim})"
                             + "".join(f" {m['case']}@{m['k']} {'?' if rmargin(m) is None else round(rmargin(m), 3)}"
                                       for m in r["misses"]) + ("" if st == PASS else " FAIL"))
            if case not in informational:
                sts.append(st)
            else:
                parts[-1] = "(info) " + parts[-1]
    status = comb(*sts)
    say(R.tp, "REFEED", status, parts[0])
    for p in parts[1:]:
        print(" " * 24 + p)
    return status


# ---- LONG
def rule_long(R):
    sts, parts = [], []
    for c in ("stock-spec", "stock-sabotage", "t2-half-spec", "t3-half-spec", "t2-half-sabotage", "t3-half-sabotage"):
        r = R.accept(c, "long-start")
        if not r:
            sts.append(NR); parts.append(f"{c} NOT RUN")
        else:
            ok = (r["draft_tokens"] or 0) > 0
            sts.append(PASS if ok else FAIL); parts.append(f"{c} {int(r['draft_tokens'] or 0)} drafts")
    for w, lab in (("tput", "tput-start"), ("long", "long-start")):
        ref = R.accept("stock-spec", lab)
        for c in ("t2-half-spec", "t3-half-spec"):
            r = R.accept(c, lab)
            if not ref or not r or ref["acceptance"] is None or r["acceptance"] is None:
                sts.append(NR); parts.append(f"acc {w} {c} NOT RUN"); continue
            d = r["acceptance"] - ref["acceptance"]
            ok = abs(d) <= ACC_TOL
            sts.append(PASS if ok else FAIL)
            parts.append(f"acc {w} {c} {r['acceptance']:.3f} vs stock {ref['acceptance']:.3f}{'' if ok else ' FAIL'}")
    return say(R.tp, "LONG", comb(*sts), "; ".join(parts))


# ---- DET (carried from v1) and DRIVER
def rule_det(R):
    sts, parts = [], []
    for c in ("stock-spec", "t2-half-spec", "t3-half-spec"):
        p = R.cdir(c)
        try:
            ok = trace(p, 1) == trace(p, 2)
            sts.append(PASS if ok else FAIL); parts.append(f"{c} {'identical' if ok else 'DIFFERENT'}")
        except Exception:
            sts.append(NR); parts.append(f"{c} NOT RUN")
    return say(R.tp, "DET", comb(*sts), "; ".join(parts))


def rule_driver(R):
    cases = ("stock-off", "stock-spec", "stock-sabotage", "t2-half-off", "t2-half-spec", "t2-half-sabotage",
             "t3-half-off", "t3-half-spec", "t3-half-sabotage", "stock-spec-fu")
    bad = sorted(set(sum((R.case_failed(c) for c in cases), [])))
    other = sorted(set(sum(R.failed.values(), [])) - set(bad))
    return say(R.tp, "DRIVER", FAIL if bad else PASS,
               f"required-case failures {bad or 'none'}; other (not gating) {other or 'none'}")


def info_ngram(R):
    v = shifts(R, "t2-half-off", "t2-half-ngram")
    A = R.gtokens("t2-half-ngram")
    if A is None:
        p = R.cdir("t2-half-ngram")
        print(f"(info)    TP{R.tp}: t2-half-ngram {'has no greedy-long (no glong)' if p else 'not run'}")
        return
    print(f"(info)    TP{R.tp}: t2-half-off -> t2-half-ngram drift {fmt(stats(v)) if v else 'n/a'}; "
          f"long leg {R.accept('t2-half-ngram', 'long-start')}")


def verdict(tp, dirs):
    R = Run(tp, dirs)
    print(f"== Gate S v2 TP{tp}: " + ", ".join(str(d) for d in R.dirs))
    if not R.dirs:
        print(f"SPEC GATE v2 TP{tp}: NOT RUN (no artifacts)")
        return
    res = {"(A)": rule_a(R), "ROLLBACK": rule_rollback(R), "DRIFT": rule_drift(R),
           "REFEED": rule_refeed(R, ("t2-half-ngram",) if R.cdir("t2-half-ngram") else ()),
           "LONG": rule_long(R), "DET": rule_det(R), "DRIVER": rule_driver(R)}
    info_ngram(R)
    overall = {FAIL: "FAIL", NR: "INCOMPLETE", PASS: "PASS"}[comb(*res.values())]
    print(f"SPEC GATE v2 TP{tp}: " + "  ".join(f"{k} {v}" for k, v in res.items()) + f"  => {overall}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--tp"]:
        verdict(int(a[1]), a[2:] or DEFAULTS[int(a[1])])
    else:
        for tp in (2, 4):
            verdict(tp, DEFAULTS[tp])
