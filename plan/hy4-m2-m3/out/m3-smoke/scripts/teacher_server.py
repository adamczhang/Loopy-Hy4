"""m3-smoke: minimal batched OpenAI-compatible /v1/chat/completions server for Qwen2.5-0.5B (HF transformers).

Only used to give loop_data.collect a real T=1 teacher on this machine. Usage:
  python teacher_server.py MODEL_DIR PORT [MAX_BATCH]
"""
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, PORT = sys.argv[1], int(sys.argv[2])
MAX_BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 32
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
jobs: "queue.Queue[tuple[dict, dict, threading.Event]]" = queue.Queue()
stats = {"requests": 0, "tokens": 0, "seconds": 0.0}


def worker():
    while True:
        batch = [jobs.get()]
        deadline = time.monotonic() + 0.2
        while len(batch) < MAX_BATCH:
            try:
                batch.append(jobs.get(timeout=max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                break
        req0 = batch[0][0]
        texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r, _, _ in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        limit = max(int(r.get("max_tokens", 512)) for r, _, _ in batch)
        t0 = time.monotonic()
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=limit, do_sample=True, temperature=req0.get("temperature", 0.7),
                top_p=req0.get("top_p", 0.8), top_k=req0.get("top_k", 20) or None,
                repetition_penalty=req0.get("repetition_penalty", 1.0), eos_token_id=sorted(EOS),
                pad_token_id=tok.pad_token_id,
            )
        dt = time.monotonic() - t0
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        for (req, slot, done), ids in zip(batch, gen):
            cap = int(req.get("max_tokens", 512))
            cut, reason = [], "length"
            for t in ids[:cap]:
                if t in EOS:
                    reason = "stop"
                    break
                cut.append(t)
            slot["reply"] = {
                "model": req.get("model"),
                "choices": [{"index": 0, "finish_reason": reason,
                             "message": {"role": "assistant", "content": tok.decode(cut)}}],
                "usage": {"completion_tokens": len(cut) + (reason == "stop")},
            }
            stats["tokens"] += len(cut)
            done.set()
        stats["requests"] += len(batch)
        stats["seconds"] += dt
        print(json.dumps({"batch": len(batch), "max_new": limit, "seconds": round(dt, 2), **stats}), flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        slot, done = {}, threading.Event()
        jobs.put((req, slot, done))
        done.wait()
        body = json.dumps(slot["reply"]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


threading.Thread(target=worker, daemon=True).start()
print(json.dumps({"ready": PORT}), flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
