#!/usr/bin/env python3
"""Run the M2 probe set against a live Radiance server: one client, sequential, greedy, thinking off.
Usage: run_probes.py OUTFILE.jsonl   Env: PORT (18381), MODEL (hy4-flash). Writes one JSON line per item."""
import json, os, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BASE = f"http://127.0.0.1:{os.environ.get('PORT', '18381')}"
MODEL = os.environ.get("MODEL", "hy4-flash")
items = [json.loads(l) for l in (HERE / "probes.jsonl").read_text().splitlines() if l.strip()]
out = open(sys.argv[1], "w")
t_all, toks = time.time(), 0
for k, it in enumerate(items, 1):
    body = {"model": MODEL, "messages": [{"role": "user", "content": it["prompt"]}], "temperature": 0, "top_p": 1.0,
            "seed": 12345, "max_tokens": it["max_tokens"], "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    t0 = time.time()
    try:
        req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        c = r["choices"][0]
        rec = {"id": it["id"], "content": c["message"].get("content") or "", "finish": c.get("finish_reason"),
               "completion_tokens": r.get("usage", {}).get("completion_tokens"),
               "prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "sec": round(time.time() - t0, 3)}
        toks += rec["completion_tokens"] or 0
    except Exception as e:
        rec = {"id": it["id"], "error": repr(e), "sec": round(time.time() - t0, 3)}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    if k % 10 == 0:
        print(f"{k}/{len(items)} {time.time() - t_all:.0f}s", flush=True)
wall = time.time() - t_all
print(json.dumps({"items": len(items), "wall_s": round(wall, 1), "completion_tokens": toks,
                  "tok_s_incl_prefill": round(toks / wall, 1)}))
