#!/usr/bin/env python3
"""M2 analysis. analyze.py pick -> the T=3 case name; analyze.py report -> results.json + results.md tables."""
import hashlib, json, math, re, struct, sys
from pathlib import Path

O = Path(__file__).resolve().parent.parent
ART = O / "runs-keptn"
SWEEP = ["base", "c11-l1", "c11-l05", "c21-l1", "c21-l05"]


def graded(c, f="probes.graded.jsonl"):
    p = ART / c / f
    return {x["id"]: x for x in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def mcnemar(b, c):  # exact two-sided binomial on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pick():
    base = graded("base")
    rows = []
    for c in SWEEP[1:]:
        g = graded(c)
        if not g:
            continue
        rw = sum(base[i]["ok"] and not g[i]["ok"] for i in g)
        rows.append((c, sum(x["ok"] for x in g.values()), rw))
    best_core = {}
    for c, acc, rw in rows:
        core = "11-20" if c.startswith("c11") else "21-30"
        best_core[core] = max(best_core.get(core, (-1, 0, "")), (acc, -rw, c))
    core = "11-20"
    if "21-30" in best_core and best_core["21-30"][:2] > best_core.get("11-20", (-1, 0))[:2]:
        core = "21-30"
    cand = sorted([r for r in rows if r[0].startswith("c11" if core == "11-20" else "c21")],
                  key=lambda r: (r[1], -r[2], r[0].endswith("l05")), reverse=True)
    lam = "05" if cand[0][0].endswith("l05") else "1"
    print(f"t3-{core}-l{lam}")


def fp_greedy(d):
    doc = json.loads((d / "code000-probe.json").read_text())
    ph = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    return [r["sha256"] for r in ph["texts"]], [r.get("name", f"g{i}") for i, r in enumerate(ph["texts"], 1)]


def fp_trace(d):
    out = []
    for i in range(1, 6):
        row = json.loads((d / f"p1-{i}.json").read_text())
        c = row["choices"][0]
        toks = [[t["token"], struct.pack("!d", t["logprob"]).hex()] for t in c["logprobs"]["content"]]
        out.append(hashlib.sha256(json.dumps([c["message"]["content"], c["finish_reason"], toks,
                                              row["usage"]["completion_tokens"]], ensure_ascii=False).encode()).hexdigest())
    return out


def tput(d):
    try:
        return round(json.loads((d / "throughput-1.json").read_text())["aggregate_tok_s"], 1)
    except Exception:
        return None


def probe_rate(d):
    for l in reversed((d / "steps.log").read_text().splitlines()) if (d / "steps.log").exists() else []:
        if l.startswith("{") and "tok_s_incl_prefill" in l:
            return json.loads(l)
    return None


def report():
    R = {"step0": {}, "sweep": {}}
    s0 = {c: ART / c for c in ("s0-stock", "s0-t1")}
    if all((d / "p1-5.json").exists() for d in s0.values()):
        gs, names = fp_greedy(s0["s0-stock"]); gt, _ = fp_greedy(s0["s0-t1"])
        ts, tt = fp_trace(s0["s0-stock"]), fp_trace(s0["s0-t1"])
        R["step0"] = {"greedy_equal": sum(a == b for a, b in zip(gs, gt)), "greedy_n": len(gs),
                      "trace_equal": sum(a == b for a, b in zip(ts, tt)), "trace_n": len(ts),
                      "greedy_sha_m350": dict(zip(names, gs)), "trace_fp_m350": ts,
                      "loopnote": {c: (d / "loopnote.txt").read_text().strip() for c, d in s0.items()}}
        old = O.parent.parent.parent / "hy4-serve-g0/out/mseries-serve/runs/m350-stock"
        if (old / "p1-5.json").exists():  # informational: mseries-serve m350-stock ran without the EPS variable
            R["step0"]["vs_mseries_m350_stock"] = {"greedy_equal": sum(a == b for a, b in zip(gs, fp_greedy(old)[0])),
                                                    "trace_equal": sum(a == b for a, b in zip(ts, fp_trace(old)))}
    base = graded("base")
    cases = SWEEP + sorted(p.name for p in ART.glob("t3-*") if p.is_dir())
    for c in cases:
        g = graded(c)
        if not g:
            continue
        d = ART / c
        raw = {x["id"]: x for x in map(json.loads, (d / "probes.jsonl").read_text().splitlines())}
        r = {"correct": sum(x["ok"] for x in g.values()), "n": len(g),
             "by_kind": {k: f"{sum(x['ok'] for x in g.values() if x['kind'] == k)}/{sum(x['kind'] == k for x in g.values())}"
                         for k in ("math", "reasoning", "code")},
             "mean_tokens": round(sum(x["completion_tokens"] or 0 for x in g.values()) / len(g), 1),
             "flags": {}, "tput1_128": tput(d), "probe_run": probe_rate(d),
             "loopnote": (d / "loopnote.txt").read_text().strip() if (d / "loopnote.txt").exists() else None,
             "env": (d / "env.txt").read_text().strip() if (d / "env.txt").exists() else ""}
        for x in g.values():
            for f in x["flags"]:
                r["flags"][f] = r["flags"].get(f, 0) + 1
        if base and c != "base":
            rw = [i for i in g if base[i]["ok"] and not g[i]["ok"]]
            wr = [i for i in g if not base[i]["ok"] and g[i]["ok"]]
            braw = {x["id"]: x for x in map(json.loads, (ART / "base" / "probes.jsonl").read_text().splitlines())}
            r.update({"right_to_wrong": rw, "wrong_to_right": wr, "mcnemar_p": round(mcnemar(len(rw), len(wr)), 3),
                      "same_text_as_base": sum(raw[i].get("content") == braw[i].get("content") for i in raw)})
        if c == "base" and (d / "probes-rep2.graded.jsonl").exists():
            g2 = graded(c, "probes-rep2.graded.jsonl")
            raw2 = {x["id"]: x for x in map(json.loads, (d / "probes-rep2.jsonl").read_text().splitlines())}
            r["rep2"] = {"correct": sum(x["ok"] for x in g2.values()),
                         "same_text": sum(raw[i].get("content") == raw2[i].get("content") for i in raw)}
        R["sweep"][c] = r
    (O / "results.json").write_text(json.dumps(R, indent=1))
    md = ["| config | correct | math | reasoning | code | r→w | w→r | McNemar p | same text | mean tok | degenerate / caps | c1 tok/s | loop note |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in R["sweep"].items():
        fl = ", ".join(f"{k} {v}" for k, v in sorted(r["flags"].items())) or "none"
        note = (r["loopnote"] or "").split(": ", 1)[-1]
        md.append(f"| {c} | {r['correct']}/{r['n']} | {r['by_kind']['math']} | {r['by_kind']['reasoning']} | "
                  f"{r['by_kind']['code']} | {len(r.get('right_to_wrong', []))} | {len(r.get('wrong_to_right', []))} | "
                  f"{r.get('mcnemar_p', '—')} | {r.get('same_text_as_base', '—')} | {r['mean_tokens']} | {fl} | "
                  f"{r['tput1_128']} | {note} |")
    (O / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(R["step0"], indent=1)[:1500])


{"pick": pick, "report": report}[sys.argv[1]]()
