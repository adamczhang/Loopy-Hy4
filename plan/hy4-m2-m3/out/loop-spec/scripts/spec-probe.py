#!/usr/bin/env python3
"""hy4-loop/spec: per-prompt greedy tokens with their top-5 logprobs, and teacher-forced refeed, against a
running server (stdlib only). One request at a time (1 client), a cold prefix cache before every request,
so every case runs the same batch shapes; only the verify rows (speculation on/off) differ.

  spec-probe.py greedy OUT SET   OUT/greedy-SET.json: per prompt the generated ids and, per position, the
                                 top-5 [id, logprob] (n_probs 5); the verdict compares cases prompt by prompt
  spec-probe.py refeed OUT SET   OUT/refeed-SET.json: checks.py's refeed (generate G through the verify path,
                                 then re-feed P+G[:k] cold and check the clean prefill's argmax is G[k]), with
                                 the top-5 logprobs of both sides so a miss carries its margin
SET: short  G0's five prompts (128 tok) + Code000's three GREEDY prompts (256 tok), as checks.py refeed
     long   two ~6-7K-token prompts of repository C++ (probe.py's arrival5.7K, long_prompt(22000, 5701), and
            pf6's corpus walk, long_prompt(22000, 7), both unstamped), 256 tok each: past the 512-token
            sliding window (ring wrap) and the 2048-key dense limit (sparse selection, pooled keys)
Env: PORT (18381), RAD_SRC (the corpus long_prompt reads; spec-check.sh sets it).
"""
import json, os, sys, urllib.request
from pathlib import Path

BASE = f"http://127.0.0.1:{os.environ.get('PORT', '18381')}"
RUNNER = Path(__file__).resolve().parents[3].parent / "hy4-serve-g0" / "out" / "m1-runner"
NPROBS = 5
KS = {"short": (1, 16, 64, 120, 200, 250), "long": (1, 64, 128, 200, 255)}


def call(path, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw.decode(errors="replace")[:500]}


def prompts(which):
    if which == "short":
        g0 = [p for p in (RUNNER / "prompts-g0.txt").read_text().splitlines() if p.strip()]
        greedy = json.loads((RUNNER / "prompts-code000-greedy.json").read_text())
        return [(f"g0-{i}", p, 128) for i, p in enumerate(g0, 1)] + \
               [(f"greedy-{i}", p, 256) for i, p in enumerate(greedy, 1)]
    sys.path.insert(0, str(RUNNER / "reference" / "tools"))
    from prompts import long_prompt  # noqa: E402  (reads RAD_SRC)
    return [("arrival5.7K", long_prompt(22000, 5701), 256), ("pf6", long_prompt(22000, 7), 256)]


def tokenize(prompt):
    return call("/tokenize", {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none",
                              "chat_template_kwargs": {"enable_thinking": False}})["tokens"]


def complete(P, n):
    """Greedy from token ids P, cold cache: (ids, per-position top-5 [[id, logprob], ...], finish)."""
    call("/reset_prefix_cache", {})
    r = call("/completion", {"prompt": P, "n_predict": n, "temperature": 0, "seed": 12345,
                             "return_tokens": True, "n_probs": NPROBS})
    ids = r.get("tokens") or []
    top = [[[a.get("id"), a.get("logprob")] for a in (e.get("top_logprobs") or e.get("top_probs") or [])]
           for e in (r.get("completion_probabilities") or [])]
    return ids, top, r.get("stop_type")


def greedy(out, which):
    rows = []
    for name, prompt, n in prompts(which):
        P = tokenize(prompt)
        ids, top, stop = complete(P, n)
        rows.append({"name": name, "prompt_tokens": len(P), "max": n, "ids": ids, "top": top, "stop": stop})
        print(f"greedy {which} {name}: prompt {len(P)} tok, gen {len(ids)}, stop {stop}", flush=True)
    if which == "long":
        short = [r["name"] for r in rows if r["prompt_tokens"] < 4096]
        assert not short, f"long prompts under 4096 tokens: {short} (RAD_SRC corpus missing?)"
    (out / f"greedy-{which}.json").write_text(json.dumps({"set": which, "prompts": rows}))


def gap(top, own, other):
    """Logprob of `own` minus `other` in one position's top-5; (value, lower_bound) or (None, False)."""
    d = {t[0]: t[1] for t in top if t and t[1] is not None}
    if own not in d:
        return None, False
    if other in d:
        return d[own] - d[other], False
    return d[own] - min(d.values()), True


def refeed(out, which):
    rows = []
    for name, prompt, n in prompts(which):
        P = tokenize(prompt)
        G, gtop, _ = complete(P, n)
        L = len(G)
        ks = sorted({k for k in KS[which] + (L // 2, L - 1) if 0 < k < L})
        for k in ks:
            got, ctop, _ = complete(P + G[:k], 1)
            got = got[0] if got else None
            row = {"case": name, "prompt_tokens": len(P), "gen": L, "k": k, "want": G[k], "got": got,
                   "agree": got == G[k]}
            if not row["agree"]:
                mc, lc = gap(ctop[0] if ctop else [], got, G[k])           # clean prefill: got over want
                mg, lg = gap(gtop[k] if k < len(gtop) else [], G[k], got)  # verify path: want over got
                row.update(margin_clean=mc, margin_gen=mg, lower_bound=lc or lg)
            rows.append(row)
    agree = sum(r["agree"] for r in rows)
    s = {"set": which, "checks": len(rows), "agree": agree, "misses": [r for r in rows if not r["agree"]]}
    (out / f"refeed-{which}.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print("refeed", which, json.dumps({"checks": len(rows), "agree": agree,
                                       "misses": [(r["case"], r["k"], r.get("margin_clean"), r.get("margin_gen"))
                                                  for r in s["misses"]]}))


if __name__ == "__main__":
    mode, out, which = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    assert mode in ("greedy", "refeed") and which in KS, __doc__
    out.mkdir(parents=True, exist_ok=True)
    {"greedy": greedy, "refeed": refeed}[mode](out, which)
