import concurrent.futures
import json
import os
import sys
import threading
import urllib.request
from pathlib import Path

out = Path(sys.argv[1])
url = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
prompts = [
    "List the numbers 1 to 200 separated by commas.",
    "Summarize this passage in one sentence: " + "The alder grows near the river. " * 240,
    "Name the animal in this passage in one word: " + "The fox listened for the wind. " * 360,
    "Give a three-word title for this passage: " + "Moonlight lit the quiet harbour. " * 480,
]

def request(i, first):
    body = {"model": "hy4-flash", "messages": [{"role": "user", "content": prompts[i]}],
            "temperature": 0, "seed": 12345, "max_tokens": 192 if i == 0 else 32,
            "ignore_eos": i == 0, "reasoning_effort": "none", "stream": i == 0,
            "logprobs": i != 0}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        if i:
            choice = json.load(resp)["choices"][0]
            result = (choice["message"]["content"], choice["finish_reason"], choice["logprobs"])
        else:
            chunks, finish = [], None
            for line in resp:
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                choices = json.loads(line[5:])["choices"]
                if choices:
                    choice = choices[0]
                    if text := choice["delta"].get("content"):
                        chunks.append(text)
                        first.set()
                    finish = choice.get("finish_reason") or finish
            result = ("".join(chunks), finish, None)
    assert result[0] and result[1], (i, result)
    return result

def batch():
    first = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        short = pool.submit(request, 0, first)
        assert first.wait(45), "streaming request never began decoding"
        others = [pool.submit(request, i, first) for i in range(1, 4)]
        return [result.result() for result in [short, *others]]

results = []
for rep in range(2):
    # Mark each turn for the shell's two separate mixed-step checks.
    before = (out / "server.log").stat().st_size
    results.append(batch())
    with (out / "server.log").open("rb") as log:
        log.seek(before)
        steps = [line.decode(errors="replace").strip() for line in log if b" MIXED n_seq=" in line]
    (out / f"mixed-{rep + 1}.json").write_text(json.dumps(results[-1], indent=2))
    (out / f"mixed-steps-{rep + 1}.txt").write_text("\n".join(steps))
    assert steps, f"run {rep + 1} never scheduled mixed prefill/decode"
assert results[0] == results[1], "concurrent response mismatch"
