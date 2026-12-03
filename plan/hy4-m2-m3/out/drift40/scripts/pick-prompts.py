#!/usr/bin/env python3
"""hy4-loop drift40: write the 40-prompt short set (../prompts.json). Stdlib only; run once, the output is frozen.

  The 8 prompts of spec-probe.py's short leg, unchanged (G0's five at 128 tokens, Code000's three GREEDY at 256),
  plus 32 from the M4 probe set out/m4-prep-v3/probe.jsonl (split "probe", all held out from training), at 256 tokens
  (the short leg's longer length): math 11 (6 Level 4, 5 Level 5), code 10 (2 per TACO difficulty), reasoning 11
  (one per task kind, 10 kinds, plus one more). Within each group the order is sha256("drift40:" + id), so the pick
  is deterministic and not by file position. The probe set has no chat bucket (nor has heldout.jsonl): chat-style
  prompts are only G0's five.
"""
import collections, hashlib, json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2]                     # plan/hy4-m2-m3/out
RUNNER = OUT.parents[1] / "hy4-serve-g0" / "out" / "m1-runner"
QUOTA = {("math", "Level 4"): 6, ("math", "Level 5"): 5}
QUOTA.update({("code", d): 2 for d in ("EASY", "MEDIUM", "MEDIUM_HARD", "HARD", "VERY_HARD")})
REASONING = 11

rows = [json.loads(l) for l in (OUT / "m4-prep-v3/probe.jsonl").read_text().splitlines() if l.strip()]
assert all(r["split"] == "probe" and r["messages"] == [{"role": "user", "content": r["prompt"]}] for r in rows)
key = lambda r: hashlib.sha256(("drift40:" + r["id"]).encode()).hexdigest()
groups = collections.defaultdict(list)
for r in sorted(rows, key=key):
    groups[(r["bucket"], r["difficulty"])].append(r)
pick = []
for g, n in QUOTA.items():
    assert len(groups[g]) >= n, g
    pick += groups[g][:n]
kinds = sorted(k for k in groups if k[0] == "reasoning")
assert len(kinds) == 10, kinds
rs = [groups[k][0] for k in kinds]
rest = sorted((r for k in kinds for r in groups[k][1:]), key=key)
rs += rest[:REASONING - len(rs)]
pick += rs

g0 = [p for p in (RUNNER / "prompts-g0.txt").read_text().splitlines() if p.strip()]
greedy = json.loads((RUNNER / "prompts-code000-greedy.json").read_text())
out = [{"name": f"g0-{i}", "prompt": p, "n": 128, "bucket": "chat", "source": "prompts-g0.txt"} for i, p in enumerate(g0, 1)]
out += [{"name": f"greedy-{i}", "prompt": p, "n": 256, "bucket": "code", "source": "prompts-code000-greedy.json"}
        for i, p in enumerate(greedy, 1)]
out += [{"name": f"p{j:02d}-{r['bucket']}", "prompt": r["prompt"], "n": 256, "bucket": r["bucket"],
         "source": "m4-prep-v3/probe.jsonl", "id": r["id"], "difficulty": r["difficulty"]} for j, r in enumerate(pick, 1)]
assert len(out) == 40 and len({o["name"] for o in out}) == 40
(OUT / "drift40/prompts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(collections.Counter(o["bucket"] for o in out))
for o in out[8:]:
    print(o["name"], o["id"], o["difficulty"], len(o["prompt"]))
