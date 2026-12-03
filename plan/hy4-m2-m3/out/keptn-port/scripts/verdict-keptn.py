#!/usr/bin/env python3
"""hy4-loop: G0 + Gate 1 verdict for stock 2.4.1 + keptn r3.2 port (from m1-runner verdict.py). Missing cases never crash it."""
import hashlib, json, re, struct, sys
from pathlib import Path

art = Path(sys.argv[1])
out = {}


def greedy(d):
    doc = json.loads((d / "code000-probe.json").read_text())
    ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    assert len(ph["texts"]) == 4 and all(r["gen"] > 0 for r in ph["texts"])
    return [r["sha256"] for r in ph["texts"]]


def c1(d):
    try:
        doc = json.loads((d / "code000-probe.json").read_text())
        ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "c1")
        return round(ph["agg_tps"], 1)
    except Exception:
        return None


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


def parity(name, a, b):
    try:
        m = [sum(x == y for x, y in zip(*p)) for p in ((greedy(a), greedy(b)), (trace(a, 1), trace(b, 1)))]
        line = f"{name}: {m[0]}/4 greedy, {m[1]}/5 traces"
        ok = m == [4, 5]
    except Exception as e:
        line, ok = f"{name}: MISSING/ERROR ({type(e).__name__}: {e})", False
    print(line)
    return ok


def det(case):
    try:
        ok = trace(art / case, 1) == trace(art / case, 2)
        print(f"determinism {case}: {'identical' if ok else 'DIFFERENT'} (5 prompts x2)")
    except Exception as e:
        ok = False
        print(f"determinism {case}: MISSING/ERROR ({e})")
    return ok


def jload(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


print("== G0: pristine r3.2 plugin on stock 2.4.1 (hashes recorded in stock/)")
try:
    print("stock greedy sha256:", " ".join(h[:12] for h in greedy(art / "stock")))
    print("stock G0 traces:", " ".join(h[:12] for h in trace(art / "stock", 1)))
except Exception as e:
    print(f"stock: MISSING/ERROR ({e})")
print("== gate (a): the port with the loop off reproduces the pristine plugin")
a1 = parity("stock -> port, no loop variable", art / "stock", art / "off")
a2 = parity("stock -> port, RADIANCE_LOOP_PASSES=1", art / "stock", art / "t1")
a3 = True
print("== gate (b): controls T=1 vs T=2 lambda=0")
b1 = parity("t1-controls -> t2-zero", art / "t1-controls", art / "t2-zero")
ll = (art / "t2-zero/loopline.txt").read_text().strip() if (art / "t2-zero/loopline.txt").exists() else ""
b2 = "Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor" in ll
print(f"t2-zero loop line: {'present' if b2 else 'MISSING'}: {ll[:160]}")
print("== informational")
parity("stock -> t1-controls (graph controls cost)", art / "stock", art / "t1-controls")
dets = {c: det(c) for c in ("stock", "t2-half", "t2-one", "t3-half")}  # S2: stock null run
for c in ("t1-controls", "t2-half"):
    r = jload(art / c / "resume.json")
    print(f"resume {c}: " + (json.dumps({k: r[k] for k in ('prompt_tokens', 'cached_2', 'cache_hit_2', 'identical')}) if r else "MISSING"))
rf = {}
for c in ("t1-controls", "t2-half"):
    r = jload(art / c / "refeed.json")
    rf[c] = r and r["summary"]
    print(f"refeed {c}: " + (f"{r['summary']['agree']}/{r['summary']['checks']} agree, misses "
                              f"{[(m['case'], m['k']) for m in r['summary']['misses']]}" if r else "MISSING"))
if rf.get("t1-controls") and rf.get("t2-half"):
    miss_c = rf["t1-controls"]["checks"] - rf["t1-controls"]["agree"]
    miss_t = rf["t2-half"]["checks"] - rf["t2-half"]["agree"]
    print(f"R3 (T=2 within one miss of controls): {'yes' if miss_t <= miss_c + 1 else 'NO'} ({miss_t} vs {miss_c})")
failed = [l for l in (art / "failed").read_text().splitlines() if l.strip()] if (art / "failed").exists() else []
for c in ("mixed-controls", "mixed-t2-half"):
    bad = [f for f in failed if f.startswith(c + ":")]
    have = (art / c / "mixed-2.json").exists()
    print(f"mixed {c}: {'pass' if have and not bad else 'FAIL ' + str(bad) if bad else 'MISSING'}")
for c in ("variant-layer", "variant-reuse", "variant-every"):
    bad = [f for f in failed if f.startswith(c + ":")]
    outs = [jload(art / c / f"smoke-{i}.json") for i in (1, 2)]
    txt = [o["choices"][0]["message"]["content"] if o else None for o in outs]
    print(f"variant {c}: {'pass' if not bad and all(txt) else 'FAIL ' + str(bad)} {txt[0]!r:.60}")
print("== tok/s, one client")
for c in ("stock", "off", "t1-controls", "t2-zero", "t2-half", "t3-half"):
    t = jload(art / c / "throughput-1.json")
    print(f"{c}: probe c1 (256 tok) {c1(art / c)} | 1-client 128 tok {t and t['aggregate_tok_s']}")
print("== peak host RSS (VmHWM) and min free VRAM per case")
for d in sorted(p for p in art.iterdir() if (p / "memory.txt").exists()):
    m = (d / "memory.txt").read_text()
    hwm = [int(x) for x in re.findall(r"VmHWM:\s*(\d+)", m)]
    used = [int(x) for x in re.findall(r"VRAM used (\d+) MiB", m)]
    print(f"{d.name}: VmHWM {max(hwm) / 1048576:.1f} GiB, max card VRAM used {max(used) if used else '?'} MiB")
print(f"== failed steps ({len(failed)}): {failed}")
ga, gb = a1 and a2 and a3, b1 and b2
print(f"GATE 1: (a) {'PASS' if ga else 'FAIL'}  (b) {'PASS' if gb else 'FAIL'}")
