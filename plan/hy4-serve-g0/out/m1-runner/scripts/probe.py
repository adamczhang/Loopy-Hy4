#!/usr/bin/env python3
"""M1 probes against a running Radiance server (stdlib only).

  probe.py g0      OUT [--reps 2] [--logprobs]   five runbook prompts, 128 tok, thinking off, non-stream
  probe.py code000 OUT                           Code000 GREEDY set, 256 tok, reasoning_effort none, stream
  probe.py tput    OUT --clients N               N concurrent 128-token requests, aggregate tok/s
Env: PORT (18381), MODEL (hy4-u3).
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BASE = f"http://127.0.0.1:{os.environ.get('PORT', '18381')}"
MODEL = os.environ.get("MODEL", "hy4-u3")


def post(body, stream=False, timeout=900):
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        return json.load(r)
    text, gen, finish = [], 0, None
    for raw in r:
        ln = raw.decode(errors="replace").strip()
        if not ln.startswith("data:"):
            continue
        d = ln[5:].strip()
        if d == "[DONE]":
            break
        ev = json.loads(d)
        if ev.get("usage"):
            gen = ev["usage"].get("completion_tokens", 0)
        for ch in ev.get("choices", []):
            text.append(ch.get("delta", {}).get("content") or "")
            finish = ch.get("finish_reason") or finish
    return {"text": "".join(text), "gen": gen, "finish": finish}


def g0_body(prompt, n, logprobs):
    return {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "seed": 12345, "max_tokens": n, "stream": False, "logprobs": logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
            **({"reasoning_effort": os.environ["G0_EFFORT"]} if os.environ.get("G0_EFFORT") else {})}


def trace(resp):
    c = resp["choices"][0]
    toks = (c.get("logprobs") or {}).get("content") or []
    return {"content": c["message"].get("content"), "finish": c.get("finish_reason"),
            "tokens": [[t.get("token"), t.get("logprob")] for t in toks],
            "usage": resp.get("usage")}


def g0(out, reps, logprobs):
    prompts = [p for p in (HERE / "prompts-g0.txt").read_text().splitlines() if p.strip()]
    runs = []
    for rep in range(reps):
        tr = []
        for i, p in enumerate(prompts, 1):
            t0 = time.time()
            resp = post(g0_body(p, 128, logprobs))
            (out / f"p{rep + 1}-{i}.json").write_text(json.dumps(resp))
            t = trace(resp)
            t["secs"] = round(time.time() - t0, 2)
            tr.append(t)
        runs.append(tr)
    (out / "trace.json").write_text(json.dumps(runs[0], indent=1))
    with open(out / "greedy.txt", "w") as f:
        for i, t in enumerate(runs[0], 1):
            f.write(f"--- {i} [{t['finish']}, {t['usage'] and t['usage'].get('completion_tokens')} tok]\n{t['content']}\n")
    same = [all(r[i]["content"] == runs[0][i]["content"] and r[i]["tokens"] == runs[0][i]["tokens"]
                for r in runs) for i in range(len(prompts))]
    print(json.dumps({"prompts": len(prompts), "reps": reps, "repeatable": sum(same)}))


def code000(out):
    prompts = json.loads((HERE / "prompts-code000-greedy.json").read_text())
    res = []
    for p in prompts:
        body = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 256,
                "temperature": 0.0, "top_p": 1.0, "reasoning_effort": "none", "stream": True,
                "stream_options": {"include_usage": True}, "ignore_eos": False}
        r = post(body, stream=True)
        r["sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()
        r["chars"] = len(r["text"])
        res.append(r)
    (out / "code000-greedy.json").write_text(json.dumps(res, indent=1))
    print(json.dumps([{k: r[k] for k in ("gen", "chars", "finish")} | {"sha": r["sha256"][:12]} for r in res]))


def tput(out, clients):
    res = [None] * clients

    def one(i):
        res[i] = post(g0_body(f"Run {i + 1} of {clients}. Describe how a bicycle works in about 150 words.", 128, False))

    t0 = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(clients)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    dt = time.time() - t0
    toks = sum(r["usage"]["completion_tokens"] for r in res)
    per = [(r.get("timings") or {}).get("predicted_per_second") for r in res]
    s = {"clients": clients, "secs": round(dt, 2), "completion_tokens": toks,
         "aggregate_tok_s": round(toks / dt, 2), "per_request_decode_tok_s": per}
    (out / f"throughput-{clients}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["g0", "code000", "tput"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--clients", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"g0": lambda: g0(a.out, a.reps, a.logprobs), "code000": lambda: code000(a.out),
     "tput": lambda: tput(a.out, a.clients)}[a.mode]()
