#!/usr/bin/env python3
"""Gate 1 extra checks against a running server (stdlib only).

  checks.py resume OUT   R2: one ~5K-token prompt twice, sequentially, logprobs; second must hit the prefix
                         cache (cached_tokens > 0) and give identical content and logprob bits.
  checks.py refeed OUT   R3: teacher-forced consistency. For each G0 + Code000 GREEDY prompt: token ids P via
                         /tokenize, greedy G via /completion (return_tokens), then for several k re-feed P+G[:k]
                         with n_predict 1 after /reset_prefix_cache and check the token equals G[k].
Env: PORT (18381).
"""
import json, os, struct, sys, urllib.request
from pathlib import Path

BASE = f"http://127.0.0.1:{os.environ.get('PORT', '18381')}"
ROOT = Path(__file__).resolve().parents[2]  # out/m1-runner


def call(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw.decode(errors="replace")[:500]}


def bits(lp):
    return [[t["token"], struct.pack("!d", t["logprob"]).hex()] for t in lp["content"]]


def resume(out):
    lines = [f"Line {i}: the {['red','blue','green','amber','violet'][i % 5]} "
             f"{['fox','heron','otter','lynx','crane','badger','wren'][i % 7]} crossed bridge {i * 7 % 101}."
             for i in range(1, 421)]
    prompt = "Read the log below.\n\n" + "\n".join(lines) + "\n\nWhich animal crossed bridge 48, and on which line? Answer in one sentence."
    res = []
    for rep in (1, 2):
        r = call("/v1/chat/completions", {"model": "hy4-flash", "messages": [{"role": "user", "content": prompt}],
                                          "temperature": 0, "seed": 12345, "max_tokens": 48, "stream": False,
                                          "logprobs": True, "reasoning_effort": "none"})
        (out / f"resume-{rep}.json").write_text(json.dumps(r))
        c = r["choices"][0]
        res.append({"content": c["message"]["content"], "finish": c["finish_reason"], "bits": bits(c["logprobs"]),
                    "prompt_tokens": r["usage"]["prompt_tokens"],
                    "cached": (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")})
    s = {"prompt_tokens": res[0]["prompt_tokens"], "cached_1": res[0]["cached"], "cached_2": res[1]["cached"],
         "cache_hit_2": bool(res[1]["cached"]), "identical": res[0]["content"] == res[1]["content"]
         and res[0]["bits"] == res[1]["bits"] and res[0]["finish"] == res[1]["finish"],
         "content": res[0]["content"]}
    (out / "resume.json").write_text(json.dumps(s, indent=1))
    print("resume", json.dumps({k: v for k, v in s.items() if k != "content"}))


def refeed(out):
    g0 = [p for p in (ROOT / "prompts-g0.txt").read_text().splitlines() if p.strip()]
    greedy = json.loads((ROOT / "prompts-code000-greedy.json").read_text())
    rows = []
    for name, prompt, n in [(f"g0-{i}", p, 128) for i, p in enumerate(g0, 1)] + \
                           [(f"greedy-{i}", p, 256) for i, p in enumerate(greedy, 1)]:
        P = call("/tokenize", {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none",
                               "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
        gen = call("/completion", {"prompt": P, "n_predict": n, "temperature": 0, "seed": 12345,
                                   "return_tokens": True})
        G = gen["tokens"]
        L = len(G)
        ks = sorted({k for k in (1, 16, 64, 120, 200, 250, L // 2, L - 1) if 0 < k < L})
        for k in ks:
            call("/reset_prefix_cache", {})
            r = call("/completion", {"prompt": P + G[:k], "n_predict": 1, "temperature": 0, "seed": 12345,
                                     "return_tokens": True})
            got = (r.get("tokens") or [None])[0]
            rows.append({"case": name, "prompt_tokens": len(P), "gen": L, "k": k, "want": G[k], "got": got,
                         "agree": got == G[k]})
    agree = sum(r["agree"] for r in rows)
    s = {"checks": len(rows), "agree": agree, "misses": [r for r in rows if not r["agree"]]}
    (out / "refeed.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print("refeed", json.dumps({"checks": len(rows), "agree": agree,
                                "misses": [(r["case"], r["k"]) for r in s["misses"]]}))


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"resume": resume, "refeed": refeed}[mode](out)
