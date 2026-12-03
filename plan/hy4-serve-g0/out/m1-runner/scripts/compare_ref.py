#!/usr/bin/env python3
"""Write reference/{greedy-code000.md, greedy-g0.md, summary.json} from reference/run and compare hashes."""
import json, sys
from pathlib import Path

RF = Path(sys.argv[1])
TITLE = sys.argv[2] if len(sys.argv) > 2 else "fork 855f2b6b build"
REF = Path("/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-speedups-2/out/p1a-refresh/runs/s2-ns-A3.json")
run = RF / "run"
ours = json.loads((run / "code000-probe.json").read_text())
theirs = json.loads(REF.read_text())


def greedy(d):
    return next(p for p in d["phases"] if isinstance(p, dict) and p.get("name") == "greedy")["texts"]


def phase(d, name):
    return next((p for p in d["phases"] if isinstance(p, dict) and p.get("name") == name), None)


o, t = greedy(ours), greedy(theirs)
rows, md = [], [f"# Code000 GREEDY set on {TITLE} (u3, TP2 HIP 0+2)\n"]
for i, (a, b) in enumerate(zip(o, t)):
    name = a.get("name") or f"greedy{i + 1}"
    m = a["sha256"] == b["sha256"]
    rows.append({"name": name, "gen": a["gen"], "chars": a["chars"], "sha256": a["sha256"],
                 "ref_gen": b["gen"], "ref_chars": b["chars"], "ref_sha256": b["sha256"], "match": m})
    md += [f"## {name} — {a['gen']} tok, {a['chars']} chars, sha {a['sha256'][:16]} — match: {'y' if m else 'n'}\n",
           "```text", a.get("text", ""), "```\n"]
(RF / "greedy-code000.md").write_text("\n".join(md))

g0 = json.loads((run / "trace.json").read_text())
md = [f"# prompts-g0 set on {TITLE} (128 tok, temperature 0, thinking off)\n"]
for i, x in enumerate(g0, 1):
    md += [f"## {i} — finish {x['finish']}, {x['usage'] and x['usage'].get('completion_tokens')} tok\n", "```text",
           x["content"] or "", "```\n"]
(RF / "greedy-g0.md").write_text("\n".join(md))

summ = {"greedy_code000": rows, "matched": sum(r["match"] for r in rows), "of": len(rows)}
for name in ("c1", "c8"):
    a, b = phase(ours, name), phase(theirs, name)
    summ[name] = {"ours": {k: v for k, v in (a or {}).items() if not isinstance(v, (list, dict))},
                  "ref": {k: v for k, v in (b or {}).items() if not isinstance(v, (list, dict))}}
for f in ("throughput-1.json", "throughput-8.json"):
    if (run / f).exists():
        summ[f[:-5]] = json.loads((run / f).read_text())
(RF / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps({k: summ[k] for k in ("matched", "of")}),
      [(r["name"], r["match"], r["gen"], r["ref_gen"]) for r in rows])
