#!/usr/bin/env python3
"""engram-disk verdict: one table (case, pinned GiB, min MemAvailable, startup s, tok/s 1 / many, greedy identical).
Greedy identity is Gate 1's standard (keptn-port verdict-keptn.py): the 4 code000 greedy sha256 and the 5 G0 traces
(text, finish, tokens, logprob bits, token count) all equal to the same case on ram. Missing cases never crash it.
Usage: verdict.py ART"""
import csv, hashlib, json, re, struct, sys
from pathlib import Path

art = Path(sys.argv[1])
CASES = [("a-ram", None, 16), ("a-disk-cold", "a-ram", 16), ("a-disk-warm", "a-ram", 16),
         ("b-ram", None, None), ("b-disk", "b-ram", None), ("c-ram", None, 8), ("c-disk", "c-ram", 8)]
PIN_MAX = {"a-disk-cold": 14.0, "a-disk-warm": 14.0, "b-disk": 14.0, "c-disk": 36.0}   # hostram: ~10.5 / ~30.7 GiB
UNIT = {"B": 1 / 2**30, "KiB": 1 / 2**20, "MiB": 1 / 1024, "GiB": 1.0, "TiB": 1024.0}


def greedy(d):  # verdict-keptn.py
    doc = json.loads((d / "code000-probe.json").read_text())
    ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    assert len(ph["texts"]) == 4 and all(r["gen"] > 0 for r in ph["texts"])
    return [r["sha256"] for r in ph["texts"]]


def trace(d, rep=1, bits=True):  # verdict-keptn.py; bits=False drops the logprobs (tokens and text only)
    fps = []
    for i in range(1, 6):
        row = json.loads((d / f"p{rep}-{i}.json").read_text())
        c = row["choices"][0]
        toks = [[t["token"], struct.pack("!d", t["logprob"]).hex() if bits else None] for t in c["logprobs"]["content"]]
        assert c["finish_reason"] and toks
        fps.append(hashlib.sha256(json.dumps([c["message"]["content"], c["finish_reason"], toks,
                                              row["usage"]["completion_tokens"]], ensure_ascii=False).encode()).hexdigest())
    return fps


def same(a, b):
    try:
        g = sum(x == y for x, y in zip(greedy(a), greedy(b)))
        t = sum(x == y for x, y in zip(trace(a), trace(b)))
        tt = sum(x == y for x, y in zip(trace(a, bits=False), trace(b, bits=False)))
        return g == 4 and t == 5, f"{g}/4 greedy, {t}/5 traces ({tt}/5 without logprob bits)"
    except Exception as e:
        return False, f"MISSING/ERROR ({type(e).__name__}: {e})"


def text(p):
    try:
        return p.read_text()
    except Exception:
        return ""


def pinned(d):
    m = re.search(r"pinned by this process ([0-9.]+) (B|KiB|MiB|GiB|TiB)", text(d / "server.log"))
    return round(float(m.group(1)) * UNIT[m.group(2)], 2) if m else None


def startup(d):
    m = re.search(r"READY try (\d+) after (\d+)s", text(d / "start.txt"))
    return (int(m.group(2)), int(m.group(1))) if m else (None, None)


def tps(d, n):
    try:
        return json.loads((d / f"throughput-{n}.json").read_text())["aggregate_tok_s"]
    except Exception:
        return None


mem = {}
try:
    for r in csv.DictReader(open(art / "mem.tsv"), delimiter="\t"):
        m = mem.setdefault(r["case"], {"avail": [], "lck": [], "rss": [], "temp": []})
        for k, col in (("avail", "memavail_kb"), ("lck", "vmlck_kb"), ("rss", "vmrss_kb"), ("temp", "nvme_max_c")):
            if r.get(col):
                m[k].append(int(r[col]))
except Exception as e:
    print(f"mem.tsv: MISSING/ERROR ({e})")
gib = lambda kb: round(kb / 2**20, 1)

failed = [x for x in text(art / "failed").splitlines() if x.strip()]
ok = not failed
rows = []
hdr = ["case", "pinned GiB", "max VmLck", "min MemAvail", "startup s", "tok/s 1", "tok/s many", "many rep2",
       "greedy identical"]
for c, base, many in CASES:
    d = art / c
    if not d.is_dir():
        continue
    s, tries = startup(d)
    m = mem.get(c, {})
    g = "baseline"
    if base:
        same_ok, detail = same(d, art / base)
        g = ("yes" if same_ok else "NO") + f" vs {base}: {detail}"
        ok &= same_ok
    p = pinned(d)
    if c in PIN_MAX and (p is None or p > PIN_MAX[c]):
        ok = False
        g += f"; PINNED {p} > {PIN_MAX[c]}"
    rows.append([c, p, gib(max(m["lck"])) if m.get("lck") else None, gib(min(m["avail"])) if m.get("avail") else None,
                 f"{s}" + (f" (try {tries})" if tries and tries > 1 else "") if s is not None else None,
                 tps(d, 1), tps(d, many) if many else None, tps(d / "rep2", many) if many else None, g])

print("== engram-disk: n-gram tables on disk (disk=.cache/engram) + TP4 host-pool-mib 0, vs ram")
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr) - 1)]
for r in [hdr] + rows:
    print("  ".join(str(r[i]).ljust(w[i]) for i in range(len(hdr) - 1)) + "  " + str(r[-1]))
print("(many = 16 clients at TP4, 8 at TP2; rep2 = the same many-client run again on the same server)")

# Speed against ram (informational: flagged, not failed).
for c, base, many in CASES:
    if not base or not (art / c).is_dir() or not many:
        continue
    for n, sub in ((1, ""), (many, ""), (many, "rep2")):
        a, b = tps(art / c / sub if sub else art / c, n), tps(art / base, n)
        if a and b:
            pct = 100 * (a - b) / b
            print(f"speed {c} {n} client{'s' if n > 1 else ''}{' ' + sub if sub else ''}: {a} vs {b} tok/s "
                  f"({pct:+.1f}%){'  FLAG: more than 10% slower' if pct < -10 else ''}")
for c in ("a-disk-cold", "a-disk-warm", "b-disk", "c-disk"):
    lines = [x for x in text(art / c / "startlines.txt").splitlines() if "n-gram table" in x]
    if lines:
        print(f"{c}: " + " | ".join(re.sub(r"^\S+ ", "", x)[:140] for x in lines[:3])
              + (f" (+{len(lines) - 3} more)" if len(lines) > 3 else ""))
t = [x for v in mem.values() for x in v["temp"]]
if t:
    print(f"max NVMe temperature sampled: {max(t)} C")
if failed:
    print("failed steps: " + ", ".join(failed))
print("ENGRAM-DISK: " + ("PASS" if ok and rows else "FAIL"))
