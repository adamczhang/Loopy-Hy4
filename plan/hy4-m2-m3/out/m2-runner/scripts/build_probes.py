#!/usr/bin/env python3
"""M2 probe set: GSM8K (math, numeric), BBH (reasoning, exact answer), HumanEval (code, unit tests).
Fetches rows from the HF datasets-server (public, no auth), caches them under ../.cache/ds, writes ../probes.jsonl
and ../probe-ids.txt (item ids + sources, for M4 to exclude). Fixed seed; stdlib only."""
import json, random, re, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
CACHE = OUT / ".cache" / "ds"; CACHE.mkdir(parents=True, exist_ok=True)
API = "https://datasets-server.huggingface.co/rows?dataset={d}&config={c}&split={s}&offset={o}&length={n}"
SEED = 20261203


def rows(d, c, s, total):
    f = CACHE / f"{d.replace('/', '__')}__{c}__{s}.json"
    if f.exists():
        return json.loads(f.read_text())
    out = []
    for o in range(0, total, 100):
        u = API.format(d=d, c=c, s=s, o=o, n=min(100, total - o))
        doc = json.load(urllib.request.urlopen(u, timeout=60))
        out += [r["row"] for r in doc["rows"]]
    f.write_text(json.dumps(out))
    return out


rng = random.Random(SEED)
items = []

# GSM8K test: 30 items, brief working allowed, final line "Answer: <number>"
g = rows("openai/gsm8k", "main", "test", 1319)
for i in sorted(rng.sample(range(len(g)), 30)):
    gold = g[i]["answer"].split("####")[-1].strip().replace(",", "")
    items.append({"id": f"gsm8k/test/{i}", "kind": "math", "source": "openai/gsm8k main test", "row": i,
                  "max_tokens": 320, "gold": gold,
                  "prompt": g[i]["question"].strip() + "\n\nSolve this. Keep the working short, then end with a final "
                            "line of the form 'Answer: <number>'."})

# BBH: 5 tasks x 6 items (reasoning; exact-match targets)
BBH = ["logical_deduction_five_objects", "tracking_shuffled_objects_five_objects", "date_understanding",
       "multistep_arithmetic_two", "web_of_lies"]
for t in BBH:
    b = rows("lukaemon/bbh", t, "test", 250)
    for i in sorted(rng.sample(range(len(b)), 6)):
        items.append({"id": f"bbh/{t}/{i}", "kind": "reasoning", "task": t, "source": f"lukaemon/bbh {t} test",
                      "row": i, "max_tokens": 256, "gold": b[i]["target"].strip(),
                      "prompt": b[i]["input"].strip() + "\n\nThink briefly, then end with a final line of the form "
                                "'Answer: <answer>' (for multiple choice, give the option letter, e.g. 'Answer: (B)')."})

# HumanEval: 20 items, judged by the dataset's own check() in a no-network sandbox
h = rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
for i in sorted(rng.sample(range(len(h)), 20)):
    r = h[i]
    items.append({"id": r["task_id"], "kind": "code", "source": "openai/openai_humaneval test", "row": i,
                  "max_tokens": 384, "entry_point": r["entry_point"], "test": r["test"], "code_prompt": r["prompt"],
                  "prompt": "Complete this Python function. Reply with the complete function (including the def line) "
                            "in a single ```python code block and nothing else.\n\n```python\n" + r["prompt"].rstrip()
                            + "\n```"})

(OUT / "probes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
(OUT / "probe-ids.txt").write_text(
    f"# M2 probe set ({len(items)} items, seed {SEED}, built 2026-12-03 by m2-runner). M4 must exclude these.\n"
    "# id<TAB>source (HF dataset, config, split)<TAB>row index\n"
    + "".join(f"{x['id']}\t{x['source']}\t{x['row']}\n" for x in items))
print(len(items), {k: sum(x["kind"] == k for x in items) for k in ("math", "reasoning", "code")})
