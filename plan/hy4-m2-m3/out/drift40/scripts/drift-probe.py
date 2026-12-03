#!/usr/bin/env python3
"""hy4-loop drift40: spec-probe.py's greedy leg over the 40-prompt short set (../prompts.json), against a running
server. The request code is spec-probe.py's own (tokenize, complete: cold prefix cache, temperature 0, seed 12345,
n_probs 5), loaded in place from loop-spec/scripts and never edited, so the 8 original short prompts give the same
requests as the gate's `gshort`.

  drift-probe.py OUT      OUT/greedy-short.json, the same schema as spec-probe.py (set "short", prompts[] with name,
                          prompt_tokens, max, ids, top, stop), 40 prompts
Env: PORT (18381).
"""
import hashlib, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC_PROBE = HERE.parents[1] / "loop-spec" / "scripts" / "spec-probe.py"
PROMPTS = HERE.parent / "prompts.json"

spec = importlib.util.spec_from_file_location("spec_probe", SPEC_PROBE)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    ps = json.loads(PROMPTS.read_text())
    assert len(ps) == 40
    rows = []
    for p in ps:
        P = sp.tokenize(p["prompt"])
        ids, top, stop = sp.complete(P, p["n"])
        rows.append({"name": p["name"], "prompt_tokens": len(P), "max": p["n"], "ids": ids, "top": top, "stop": stop})
        print(f"greedy short {p['name']}: prompt {len(P)} tok, gen {len(ids)}, stop {stop}", flush=True)
    assert all(r["ids"] and len(r["top"]) == len(r["ids"]) for r in rows), "empty generation or missing top-5"
    (out / "greedy-short.json").write_text(json.dumps({
        "set": "short", "prompts_sha256": hashlib.sha256(PROMPTS.read_bytes()).hexdigest(), "prompts": rows}))
    print(f"greedy short: {len(rows)} prompts, {sum(len(r['ids']) for r in rows)} tokens", flush=True)


if __name__ == "__main__":
    assert len(sys.argv) == 2, __doc__
    main(Path(sys.argv[1]))
