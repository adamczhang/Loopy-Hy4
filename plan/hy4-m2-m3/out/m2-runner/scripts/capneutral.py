#!/usr/bin/env python3
"""Paired accuracy on the items where the baseline did not hit its token cap (cap-neutral view)."""
import json
from pathlib import Path
A = Path(__file__).resolve().parent.parent / "runs"
L = lambda c: {x["id"]: x for x in map(json.loads, open(A / c / "probes.graded.jsonl"))}
b = L("base"); cap = {i for i, x in b.items() if "length-cap" in x["flags"]}
print("base cap items", sorted(cap))
print("base repeat:", [i for i, x in b.items() if "repeat-lines" in x["flags"]])
for c in ["base", "c11-l1", "c11-l05", "c21-l1", "c21-l05", "t3-11-20-l05", "t3-21-30-l05"]:
    g = L(c); keep = [i for i in g if i not in cap]
    ok = sum(g[i]["ok"] for i in keep)
    rw = sum(b[i]["ok"] and not g[i]["ok"] for i in keep); wr = sum((not b[i]["ok"]) and g[i]["ok"] for i in keep)
    deg = sorted({f for x in g.values() for f in x["flags"] if f.startswith("repeat") or f == "empty"})
    print(f"{c} {ok}/{len(keep)} r->w {rw} w->r {wr} degenerate {deg}")
