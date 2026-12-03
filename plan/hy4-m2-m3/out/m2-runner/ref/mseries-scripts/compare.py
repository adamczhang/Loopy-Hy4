#!/usr/bin/env python3
"""mseries-serve: Gate 1 (b) on m350 + summary. Fingerprints as m1-runner gate1/scripts/verdict.py
(greedy sha256 of the 4 Code000 prompts; G0 trace = text, finish, token ids, logprob bits, count for 5 prompts)."""
import hashlib, json, re, struct, sys
from pathlib import Path

art = Path(sys.argv[1])


def greedy(d):
    doc = json.loads((d / "code000-probe.json").read_text())
    ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    return [r["sha256"] for r in ph["texts"]], [r["text"] for r in ph["texts"]]


def c1(d):
    doc = json.loads((d / "code000-probe.json").read_text())
    return round(next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "c1")["agg_tps"], 1)


def trace(d):
    fps, texts = [], []
    for i in range(1, 6):
        row = json.loads((d / f"p1-{i}.json").read_text())
        c = row["choices"][0]
        toks = [[t["token"], struct.pack("!d", t["logprob"]).hex()] for t in c["logprobs"]["content"]]
        fps.append(hashlib.sha256(json.dumps([c["message"]["content"], c["finish_reason"], toks,
                                              row["usage"]["completion_tokens"]], ensure_ascii=False).encode()).hexdigest())
        texts.append(c["message"]["content"])
    return fps, texts


def tput(d):
    try:
        return round(json.loads((d / "throughput-1.json").read_text())["aggregate_tok_s"], 1)
    except Exception:
        return None


def mem(d):
    t = (d / "memory.txt").read_text()
    hwm = [int(x) for x in re.findall(r"VmHWM:\s+(\d+) kB", t)]
    vr = [int(x) for x in re.findall(r"VRAM used (\d+) MiB", t)]
    return (round(max(hwm) / 1048576, 1) if hwm else None, max(vr) if vr else None)


rows = {}
for c in ["m350-stock", "m350-t1c", "m350-t2z", "m410-stock", "m410-par", "m450-stock"]:
    d = art / c
    if not (d / "memory.txt").exists():
        rows[c] = {"ran": False}; continue
    r = {"ran": True, "tput1_128": tput(d), "peak_rss_gib": mem(d)[0], "peak_vram_mib": mem(d)[1],
         "loopnote": (d / "loopnote.txt").read_text().strip() if (d / "loopnote.txt").exists() else None}
    try:
        r["greedy_sha"], r["greedy_text"] = greedy(d); r["c1_256"] = c1(d)
        r["trace_fp"], r["g0_text"] = trace(d)
    except Exception as e:
        r["probe_err"] = repr(e)
    rows[c] = r

out = {"cases": rows}
a, b = rows.get("m350-t1c", {}), rows.get("m350-t2z", {})
if a.get("greedy_sha") and b.get("greedy_sha"):
    g = sum(x == y for x, y in zip(a["greedy_sha"], b["greedy_sha"]))
    t = sum(x == y for x, y in zip(a["trace_fp"], b["trace_fp"]))
    out["gate1b"] = {"greedy": f"{g}/4", "traces": f"{t}/5", "pass": g == 4 and t == 5}
s = rows.get("m350-stock", {})
if s.get("greedy_sha") and a.get("greedy_sha"):
    out["controls_vs_stock"] = {"greedy": f"{sum(x == y for x, y in zip(s['greedy_sha'], a['greedy_sha']))}/4",
                                "traces": f"{sum(x == y for x, y in zip(s['trace_fp'], a['trace_fp']))}/5"}
(art / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for c, r in rows.items():
    print(c, {k: v for k, v in r.items() if k not in ("greedy_sha", "greedy_text", "trace_fp", "g0_text")})
print("gate1b", out.get("gate1b")); print("controls_vs_stock", out.get("controls_vs_stock"))
