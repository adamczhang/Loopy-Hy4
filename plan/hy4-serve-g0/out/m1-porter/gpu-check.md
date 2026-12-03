# TP2 GPU checks for the Hy4 loop port

Use the full c9e9 u3 TP2 YAML for every case, including T=3. Keep its 65,536-token context, 2,048-token batch, eight slots and 4 GiB prefix tier. The YAML already leaves speculation and KV streaming off. The zero-damping comparison requires the controlled T=1 graph because the graph controls can change stock numerics. The repeat case logs its configuration and runs the repeat traversal before restoring the saved stream with the exact BF16 λ=0 endpoint.

| Stage | Runs | Pass condition |
| --- | --- | --- |
| G0 | Stock and plain T=1 | Both reproduce the four recorded greedy hashes and five G0 traces. |
| Gate 1 | Controls T=1 and T=2 λ=0 | All four greedy hashes and all five G0 traces agree bit for bit. The server logs the T=2 loop configuration. |
| Controls cost | Controls T=1 versus stock | Record matching counts and memory figures. Differences are informational. |
| Determinism | T=2 λ=0.5, T=2 λ=1, T=3 λ=0.5 | Run the same five G0 prompts twice per case. Require identical text, tokens and logprob bits. |
| Concurrent mixed batch | T=2 λ=0.5 | Twice, start one streaming decode, then submit three prefill prompts together at its first token. Require an actual mixed step and identical generated sequences and finish reasons. |
| Variants | T=2 λ=0.5 with `MODE=layer`, then `ROUTE=reuse`, then `ENGRAM=every` | Each serves two small requests without an error, hang or crash. |
| Synthetic parse | CPU only | Both fixture pairs parse as 716 F32 tensors and 64,948,288 parameters. |

Estimate **20–35 minutes** at the observed ~26-second load time. Allow 8–14 minutes for the four full reference probes, 5–9 minutes for determinism and mixed batching, and 7–12 minutes for startup, variant smoke tests and teardown. The runner uses a 42-minute execution deadline to leave time for teardown. If full-profile placement refuses a run, save the startup log, VmHWM and available VRAM and report that case as a failure.

## Run all GPU cases

After lane go, verify unmasked HIP ordinals 0 and 2 are PCI buses 03 and 09. The run also checks the mapping in each server log. Leave the fork and model files in place.

```bash
set -euo pipefail
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
cd "$ROOT"
findmnt /run/media/adam-zhang/LAB
findmnt /run/media/adam-zhang/SERVE
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
ART=$RUNNER/engine/loop-port-r2
BUILD=$ROOT/engine/.worktrees/c9e9/build
YAML=$RUNNER/code000-tp2-nospec-u3-c9e9.yaml
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
mkdir -p "$ART"

cat > "$ART/mixed.py" <<'PY'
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
PY

export ROOT RUNNER ART BUILD YAML
flock -x "$LOCK" bash -euo pipefail <<'RUNS'
source "$RUNNER/scripts/lib.sh"
trap stop_rad EXIT
PORT=18381
gpu_idle
unset ROCR_VISIBLE_DEVICES RADIANCE_HY4_PIPE RADIANCE_PROFILE_EVERY RADIANCE_LOG_STEPS
unset RADIANCE_ARENA_RUNS RADIANCE_XS_PACE RADIANCE_XS_PACE_BYTES RADIANCE_DEBUG_ISSUE
unset RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP
unset RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM
export PATH=/opt/rocm/core-10.1/bin:$PATH
export ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= HIP_VISIBLE_DEVICES=0,2 OMP_NUM_THREADS=4
export RADIANCE_HOME=$BUILD/radiance_home
export RAD_SRC=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
export PORT MODEL=hy4-flash G0_EFFORT=none
deadline=$((SECONDS+42*60))

bounded() {
    local limit=$1 remaining=$((deadline-SECONDS))
    shift
    [ "$remaining" -gt 0 ] || { echo 'GPU lane deadline reached' >&2; return 1; }
    if [ "$remaining" -lt "$limit" ]; then limit=$remaining; fi
    timeout "$limit" "$@"
}

snapshot() {
    if [ -n "${RADPID:-}" ]; then mem_snap; fi
    for bus in 03 09; do
        dev=/sys/bus/pci/devices/0000:$bus:00.0
        read -r total < "$dev/mem_info_vram_total"
        read -r used < "$dev/mem_info_vram_used"
        printf 'bus %s VRAM free %s MiB\n' "$bus" "$(((total-used)/1048576))"
    done
}

run_case() {
    local name=$1 suite=$2
    shift 2
    local out=$ART/$name ready=0 i
    [ "$SECONDS" -lt "$deadline" ] || { echo "GPU lane deadline reached before $name" >&2; return 1; }
    mkdir -p "$out"
    temps
    [ "$(maxtemp)" -lt 81 ]
    snapshot >> "$out/memory.txt"
    env "$@" "$BUILD/bin/radiance" --config "$YAML" > "$out/server.log" 2>&1 &
    RADPID=$!
    for ((i=0;i<90 && SECONDS<deadline;i++)); do
        kill -0 "$RADPID" || { tail -30 "$out/server.log"; return 1; }
        if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models" > "$out/models.json" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    [ "$ready" -eq 1 ] || { tail -30 "$out/server.log"; return 1; }
    grep -F 'card 0000:03:00.0' "$out/server.log"
    grep -F 'card 0000:09:00.0' "$out/server.log"
    case "$name" in
        t2-zero) grep -F 'Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor' "$out/server.log";;
        t2-*|t3-*|variant-*) grep -F 'Hy4 loop:' "$out/server.log";;
    esac
    snapshot >> "$out/memory.txt"
    case "$suite" in
        parity)
            bounded 180 python3 -B "$RUNNER/reference/tools/probe.py" "$PORT" "$out/code000-probe.json" greedy
            bounded 120 python3 -I "$RUNNER/scripts/probe.py" g0 "$out" --reps 1 --logprobs
            ;;
        deterministic|mixed)
            bounded 150 python3 -I "$RUNNER/scripts/probe.py" g0 "$out" --reps 2 --logprobs
            if [ "$suite" = mixed ]; then
                bounded 240 python3 -B "$ART/mixed.py" "$out"
            fi
            ;;
        smoke)
            for i in 1 2; do
                bounded 30 curl -fsS --max-time 30 -H 'Content-Type: application/json' \
                    --data '{"model":"hy4-flash","messages":[{"role":"user","content":"Name three rivers."}],"temperature":0,"max_tokens":16,"reasoning_effort":"none"}' \
                    "http://127.0.0.1:$PORT/v1/chat/completions" > "$out/smoke-$i.json"
                python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))["choices"][0]; assert c["message"]["content"] and c["finish_reason"]' "$out/smoke-$i.json"
            done
            ;;
    esac
    kill -0 "$RADPID"
    snapshot >> "$out/memory.txt"
    stop_rad
}

run_case stock parity
run_case t1 parity RADIANCE_LOOP_PASSES=1
run_case t1-controls parity RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
run_case t2-zero parity RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
run_case t2-half mixed RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOG_STEPS=1
run_case t2-one deterministic RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=1
run_case t3-half deterministic RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5
run_case variant-layer smoke RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_MODE=layer
run_case variant-reuse smoke RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ROUTE=reuse
run_case variant-every smoke RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ENGRAM=every
RUNS
```

## Score G0, Gate 1 and positive determinism

Compare IEEE float bits in the decoded logprobs, including signed zero. Compare completion lengths independently of prefix-cache accounting. The comparison writes `verdict.txt` even when a parity assertion fails.

```bash
python3 -B - "$RUNNER" "$ART" <<'PY' | tee "$ART/verdict.txt"
import hashlib
import json
import struct
import sys
from pathlib import Path

runner, out = map(Path, sys.argv[1:])
baseline = runner / "engine/smoke-c9e93c74/run"

def greedy(directory):
    doc = json.loads((directory / "code000-probe.json").read_text())
    phase = next(p for p in doc["phases"] if isinstance(p, dict) and p.get("name") == "greedy")
    assert len(phase["texts"]) == 4 and all(row["gen"] > 0 for row in phase["texts"])
    return [row["sha256"] for row in phase["texts"]]

def fingerprint(content, finish, tokens, count):
    assert finish and tokens
    payload = [content, finish, [[t, struct.pack("!d", p).hex()] for t, p in tokens], count]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()

def trace(directory, rep):
    fingerprints = []
    for i in range(1, 6):
        row = json.loads((directory / f"p{rep}-{i}.json").read_text())
        choice = row["choices"][0]
        tokens = [[t["token"], t["logprob"]] for t in choice["logprobs"]["content"]]
        fingerprints.append(fingerprint(choice["message"]["content"], choice["finish_reason"],
                                        tokens, row["usage"]["completion_tokens"]))
    return fingerprints

def parity(name, reference, candidate, required=True):
    matches = [sum(x == y for x, y in zip(a, b))
               for a, b in ((greedy(reference), greedy(candidate)), (trace(reference, 1), trace(candidate, 1)))]
    print(f"{name}: {matches[0]}/4 greedy and {matches[1]}/5 traces match", flush=True)
    return not required or matches == [4, 5]

results = [
    parity("G0 baseline to stock", baseline, out / "stock"),
    parity("G0 stock to plain T=1", out / "stock", out / "t1"),
    parity("Gate 1 controls to T=2 lambda=0", out / "t1-controls", out / "t2-zero"),
    parity("Graph controls vs stock (informational)", out / "stock", out / "t1-controls", False),
]
for case in ("t2-half", "t2-one", "t3-half"):
    ok = trace(out / case, 1) == trace(out / case, 2)
    print(f"{case}: {'identical' if ok else 'DIFFERENT'}", flush=True)
    results.append(ok)
assert all(results), "GPU parity or determinism check failed"
PY
```

## Parse the synthetic adapters on CPU

```bash
python3 -B "$ROOT/engine/.worktrees/c9e9/tests/hy4_loop_adapter_parse.py" \
    "$ROOT/.worktrees/m1/.cache/adapters/zero.safetensors" \
    "$ROOT/.worktrees/m1/.cache/adapters/random.safetensors"
```
