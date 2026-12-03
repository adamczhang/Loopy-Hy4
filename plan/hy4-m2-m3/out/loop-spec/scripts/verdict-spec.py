#!/usr/bin/env python3
"""hy4-loop/spec: verdict for spec-check.sh (the loop under speculation). Missing cases never crash it.

Gates:
  (A) identity with DFly2 at depth 5: the pristine plugin's spec hashes are reproduced by the port with
      the loop off, PASSES=1 and controls T=1; controls T=1 -> T=2 lambda=0 is bit-identical.
  (B) the loop under speculation, compared PROMPT BY PROMPT (spec-probe.py: 8 short + 2 long ~6-7K-token
      prompts, token ids with top-5 logprobs, 1 client, cold cache each request):
      - greedy: every prompt where spec-on and spec-off differ must first differ at a near tie: the
        larger of the two runs' logprob gaps between the two disputed tokens is <= the tie. The tie is
        calibrated on stock: the largest such gap among stock's own divergences for the same comparison
        (stock-off -> stock-spec for spec on/off; stock-spec -> stock-sabotage for the rejection storm),
        floored at 0.05 and capped at 0.5 nats. Like batch shapes only: every probe is 1 client.
      - refeed (short and long): every miss is a near tie (same rule, calibrated on t1-controls-spec and
        stock-spec misses), and the count is within one of t1-controls-spec's for that set.
      - determinism, both rejection storms (acceptance < 0.1 over > 100 drafts), the long legs really
        speculated (drafts > 0), and no failed driver step in a (B) case.
  (D) TP1 (HIP 0, bus 03): the loop T=2 lambda=0.5 with DFly2, refeed short and long, same rule; or
      NO-FIT when m350 does not start on one card.
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
art = Path(sys.argv[1])
G1 = HERE.parents[1] / "keptn-port" / "gate1"   # stock spec-off, recorded by Gate 1 (same engine and plugin)
# Reuse Gate 1's parsers only (greedy, trace, c1, jload): the part of verdict-keptn.py before it prints.
src = (HERE.parents[1] / "keptn-port" / "scripts" / "verdict-keptn.py").read_text()
ns = {}
exec(src.split('print("== G0')[0], ns)
greedy, trace, c1, jload = ns["greedy"], ns["trace"], ns["c1"], ns["jload"]
TIE_FLOOR, TIE_CAP = 0.05, 0.5
failed = [l for l in (art / "failed").read_text().splitlines() if l.strip()] if (art / "failed").exists() else []


def match(a, b):
    """(greedy matches of 4, trace matches of 5), or None."""
    try:
        return (sum(x == y for x, y in zip(greedy(a), greedy(b))),
                sum(x == y for x, y in zip(trace(a, 1), trace(b, 1))))
    except Exception as e:
        print(f"  ({a.name} vs {b.name}: MISSING/ERROR {type(e).__name__}: {e})")
        return None


def exact(name, a, b):
    m = match(a, b)
    print(f"{name}: " + (f"{m[0]}/4 greedy, {m[1]}/5 traces" if m else "MISSING"))
    return m == (4, 5)


def det(case):
    try:
        ok = trace(art / case, 1) == trace(art / case, 2)
    except Exception as e:
        print(f"determinism {case}: MISSING/ERROR ({e})")
        return False
    print(f"determinism {case}: {'identical' if ok else 'DIFFERENT'} (5 prompts x2)")
    return ok


def case_failed(case):
    bad = [f for f in failed if f.split(":")[0] == case]
    if bad:
        print(f"  driver failures in {case}: {bad}")
    return bool(bad)


def accept(case, label):
    """The spec-metrics delta row whose `from` is `label` (tput-start, start, long-start)."""
    p = art / case / "steps.log"
    for l in (p.read_text().splitlines() if p.exists() else []):
        if l.startswith('{"from"'):
            r = json.loads(l)
            if r["from"] == label:
                return r
    return None


# ---- prompt-by-prompt comparison (spec-probe.py greedy-{short,long}.json)
def gtokens(case):
    rows = {}
    for s in ("short", "long"):
        d = jload(art / case / f"greedy-{s}.json")
        for r in (d or {}).get("prompts", []):
            rows[r["name"]] = r
    return rows


def gap(top, own, other):
    d = {t[0]: t[1] for t in top if t and t[1] is not None}
    if own not in d:
        return None
    return d[own] - d[other] if other in d else d[own] - min(d.values())


def first_div(ra, rb):
    """None when the ids are equal, else (position, margin or None, note)."""
    a, b = ra["ids"], rb["ids"]
    if a == b:
        return None
    n = min(len(a), len(b))
    d = next((i for i in range(n) if a[i] != b[i]), n)
    if d == n:
        return d, None, f"one run stopped at {n} ({len(a)} vs {len(b)} tokens)"
    ga = gap(ra["top"][d] if d < len(ra["top"]) else [], a[d], b[d])
    gb = gap(rb["top"][d] if d < len(rb["top"]) else [], b[d], a[d])
    if ga is None or gb is None:
        return d, None, "no logprobs at the divergence"
    return d, max(ga, gb), ""


def compare(ca, cb):
    A, B = gtokens(ca), gtokens(cb)
    names = sorted(set(A) | set(B))
    return {n: ("MISSING" if n not in A or n not in B else first_div(A[n], B[n])) for n in names}, len(names)


def tie_of(divs, what):
    ms = [v[1] for v in divs.values() if isinstance(v, tuple) and v[1] is not None]
    tie = min(TIE_CAP, max([TIE_FLOOR] + ms))
    if any(m > TIE_CAP for m in ms):
        print(f"  WARN {what}: stock itself diverges with a clear margin ({max(ms):.3f}); the tie is capped at {TIE_CAP}")
    return tie


def judge_greedy(a, b, ca, cb):
    calib, _ = compare(ca, cb)
    tie = tie_of(calib, f"{ca} -> {cb}")
    res, n = compare(a, b)
    ok = n == 10
    parts = []
    for name, v in res.items():
        st = calib.get(name)
        stock = "stock same" if st is None else "stock differs" if isinstance(st, tuple) else "stock missing"
        if v is None:
            parts.append(f"{name} same")
        elif v == "MISSING":
            parts.append(f"{name} MISSING"); ok = False
        else:
            d, m, note = v
            good = m is not None and m <= tie
            ok = ok and good
            parts.append(f"{name} {'near-tie' if good else 'CLEAR'} @{d} ({'?' if m is None else f'{m:.3f}'}"
                         f"{'; ' + note if note else ''}; {stock})")
    nd = sum(1 for v in calib.values() if isinstance(v, tuple))
    print(f"{a} -> {b}: tie {tie:.3f} (from {ca} -> {cb}: {nd} of {len(calib)} prompts differ)"
          + ("" if ok else "  FAIL") + ("" if n == 10 else f"  [{n} of 10 prompts present]"))
    for i in range(0, len(parts), 3):
        print("    " + " | ".join(parts[i:i + 3]))
    return ok


# ---- refeed (spec-probe.py refeed-{short,long}.json)
def rmisses(case, s):
    d = jload(art / case / f"refeed-{s}.json")
    return d["summary"] if d else None


def rmargin(m):
    xs = [x for x in (m.get("margin_clean"), m.get("margin_gen")) if x is not None]
    return max(xs) if len(xs) == 2 else None


def refeed_tie():
    ms = []
    for c in ("t1-controls-spec", "stock-spec"):
        for s in ("short", "long"):
            r = rmisses(c, s)
            ms += [rmargin(m) for m in (r or {}).get("misses", []) if rmargin(m) is not None]
    return min(TIE_CAP, max([TIE_FLOOR] + ms))


def judge_refeed(case, tie):
    ok = True
    for s in ("short", "long"):
        r, base = rmisses(case, s), rmisses("t1-controls-spec", s)
        if not r or not base:
            print(f"refeed {case} {s}: MISSING ({'case' if not r else 't1-controls-spec'})")
            ok = False
            continue
        bad = [m for m in r["misses"] if rmargin(m) is None or rmargin(m) > tie]
        nmiss, nbase = r["checks"] - r["agree"], base["checks"] - base["agree"]
        good = not bad and nmiss <= nbase + 1
        ok = ok and good
        print(f"refeed {case} {s}: {r['agree']}/{r['checks']} agree, {nmiss} misses (controls {nbase})"
              + "".join(f"; {m['case']}@{m['k']} margin {rmargin(m) if rmargin(m) is None else round(rmargin(m), 3)}"
                        for m in r["misses"]) + ("" if good else "  FAIL"))
    return ok


def storm(case):
    sab = accept(case, "start")
    ok = bool(sab) and sab["acceptance"] is not None and sab["acceptance"] < 0.1 and sab["draft_tokens"] > 100
    print(f"rejection storm {case}: {json.dumps(sab)} -> {'yes' if ok else 'NO'} (need acceptance < 0.1 over > 100 drafts)")
    return ok


def long_drafted(case):
    r = accept(case, "long-start")
    ok = bool(r) and (r["draft_tokens"] or 0) > 0
    print(f"long leg speculated {case}: {r and r['draft_tokens']} drafts, acceptance {r and r['acceptance']} -> {'yes' if ok else 'NO'}")
    return ok


print("== (A) identity with DFly2 at depth 5")
try:
    print("stock-spec greedy sha256:", " ".join(h[:12] for h in greedy(art / "stock-spec")))
except Exception as e:
    print(f"stock-spec: MISSING/ERROR ({e})")
a = [exact("stock-spec -> off-spec (port, loop off)", art / "stock-spec", art / "off-spec"),
     exact("stock-spec -> t1-spec (PASSES=1)", art / "stock-spec", art / "t1-spec"),
     exact("stock-spec -> t1-controls-spec (controls T=1)", art / "stock-spec", art / "t1-controls-spec"),
     exact("t1-controls-spec -> t2-zero-spec (T=2 lambda=0)", art / "t1-controls-spec", art / "t2-zero-spec")]
ll = (art / "t2-zero-spec/loopline.txt").read_text().strip() if (art / "t2-zero-spec/loopline.txt").exists() else ""
a.append("Hy4 loop: layers 11-20, 2 passes, block, damping 0" in ll)
print(f"t2-zero-spec loop line: {'present' if a[-1] else 'MISSING'}: {ll[:120]}")
a += [not case_failed(c) for c in ("stock-spec", "off-spec", "t1-spec", "t1-controls-spec", "t2-zero-spec")]
print("  (t2-zero-spec does not test virtual-KV rollback: at lambda 0 the repeat pass's output is discarded; (B) carries that)")

print("== (B) the loop under speculation, prompt by prompt (8 short + 2 long prompts, 1 client)")
m = match(G1 / "stock", art / "stock-off")
print("informational: Gate 1 stock -> stock-off (same engine, same day?): " + (f"{m[0]}/4 greedy, {m[1]}/5 traces" if m else "MISSING"))
b = [judge_greedy("t2-half-off", "t2-half-spec", "stock-off", "stock-spec"),
     judge_greedy("t3-half-off", "t3-half-spec", "stock-off", "stock-spec"),
     judge_greedy("t2-half-spec", "t2-half-sabotage", "stock-spec", "stock-sabotage")]
print("informational: " , end="")
judge_greedy("t2-half-off", "t2-half-ngram", "stock-off", "stock-spec")
rt = refeed_tie()
print(f"refeed tie {rt:.3f} (from t1-controls-spec and stock-spec misses)")
for c in ("t2-half-spec", "t3-half-spec", "t2-half-sabotage", "t2-half-ngram"):
    b.append(judge_refeed(c, rt))
for c in ("stock-spec", "t2-half-spec", "t3-half-spec"):
    b.append(det(c))
for c in ("stock-sabotage", "t2-half-sabotage"):
    b.append(storm(c))
for c in ("stock-spec", "stock-sabotage", "t2-half-spec", "t3-half-spec", "t2-half-sabotage"):
    b.append(long_drafted(c))
r = jload(art / "t2-half-spec" / "resume.json")
print("resume t2-half-spec (informational): " + (json.dumps({k: r[k] for k in ('prompt_tokens', 'cached_2', 'cache_hit_2', 'identical')}) if r else "MISSING"))
b += [not case_failed(c) for c in ("stock-off", "stock-sabotage", "t2-half-off", "t2-half-spec", "t2-half-sabotage",
                                   "t2-half-ngram", "t3-half-off", "t3-half-spec")]

print("== (C) mixed batch (informational: Gate 1's mixed.py also fails its own null run)")
for c in ("mixed-controls-spec", "mixed-t2-half-spec"):
    bad = [f for f in failed if f.startswith(c + ":")]
    have = (art / c / "mixed-2.json").exists()
    print(f"mixed {c}: {'pass' if have and not bad else 'FAIL ' + str(bad) if bad else 'MISSING'}")

print("== (D) TP1 on HIP 0 (bus 03): T=2 lambda=0.5 with DFly2, refeed short and long (the pilot is TP1)")
tp1 = "tp1-t2-half-spec"
if not (art / tp1).exists():
    d_gate = "NOT-RUN"
elif any(f.startswith(tp1 + ":start") for f in failed):
    log = art / tp1 / "server.try1.log"
    tail = log.read_text(errors="replace").splitlines()[-40:] if log.exists() else []
    oom = [l for l in tail if re.search(r"VRAM|memory|does not fit|RAD_E_NOMEM|out of", l, re.I)]
    print("  start failed; last memory lines:", *(l[:200] for l in oom[-4:]), sep="\n    ")
    d_gate = "NO-FIT" if oom else "FAIL"
else:
    ok = judge_refeed(tp1, rt) and not case_failed(tp1)
    d_gate = "PASS" if ok else "FAIL"

print("== acceptance and tok/s, one client (spec off: Gate 1 69.4 T=1, 54.7 T=2, 47.2 T=3)")
for c in ("stock-spec", "off-spec", "t1-controls-spec", "t2-zero-spec", "t2-half-spec", "t2-half-ngram",
          "t3-half-spec", tp1):
    t = jload(art / c / "throughput-1.json")
    acc = accept(c, "tput-start")
    print(f"{c}: probe c1 (256 tok) {c1(art / c)} | 1-client 128 tok {t and t['aggregate_tok_s']} | "
          f"acceptance {acc and acc['acceptance']} ({acc and int(acc['draft_accepted'])}/{acc and int(acc['draft_tokens'])} drafts)"
          + (f" suffix {acc['suffix_accepted']}/{acc['suffix_rows']}" if acc and acc.get('suffix_rows') else ""))
print("== peak host RSS (VmHWM) and max card VRAM used per case")
for d in sorted(p for p in art.iterdir() if (p / "memory.txt").exists()):
    mt = (d / "memory.txt").read_text()
    hwm = [int(x) for x in re.findall(r"VmHWM:\s*(\d+)", mt)]
    used = [int(x) for x in re.findall(r"VRAM used (\d+) MiB", mt)]
    print(f"{d.name}: VmHWM {max(hwm) / 1048576 if hwm else 0:.1f} GiB, max card VRAM used {max(used) if used else '?'} MiB")
print(f"== failed steps ({len(failed)}): {failed}")
print(f"SPEC GATE: (A) {'PASS' if all(a) else 'FAIL'}  (B) {'PASS' if all(b) else 'FAIL'}  (D TP1) {d_gate}")
