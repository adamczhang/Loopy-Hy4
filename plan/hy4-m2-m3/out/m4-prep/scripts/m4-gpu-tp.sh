#!/usr/bin/env bash
# M4 GPU steps on stock Radiance v2.4.1 + keptn r3.2 (loop port 8452620, loop OFF = T=1), m350 TP2 HIP 0+2.
#   m4-gpu.sh calibrate          158-item probe at T=1, greedy, 1 and 8 clients; tok/s; then grade + decision (CPU)
#   m4-gpu.sh collect [BATCHES]  pilot collection in 2,000-prompt batches until 2,600 kept rows or a pause flag
# Run the whole script under the lane lock, after the PM's GPU lane go:
#   flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock \
#       bash m4-gpu.sh calibrate 2>&1 | tee -a <run dir>/calibrate.log
# Env overrides: SETS (frozen set dir; default out/m4-prep, or out/m4-prep-v2 after a swap), RUN (results dir),
#   WT (loop_data checkout), BATCH_SIZE (2000). The server this script starts is stopped on exit (one SIGTERM, wait).
set -uo pipefail
STEP=${1:?usage: m4-gpu.sh calibrate|collect [BATCHES]}; MAXBATCH=${2:-4}
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
PLAN=$ROOT/plan/hy4-m2-m3/out
HERE=$(cd "$(dirname "$0")" && pwd)
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # ROCm core-10.2; temps maxtemp gpu_idle start_rad stop_rad
SETS=${SETS:-$PLAN/m4-prep}
RUN=${RUN:-$PLAN/m4-run}; mkdir -p "$RUN"
WT=${M4_WT:-/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea}   # PM: env.sh sets WT to the m1 worktree; use M4_WT to override
PY=$WT/.venv/bin/python TOK=$WT/.cache/m4/tokenizer
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance      # stock v2.4.1, unmodified
HOME_PORT=$K/.home
YAML=${M4_YAML:-$HERE/../radiance-m350.yaml}                                        # = keptn-port/scripts/tp2-m350-nospec.yaml
M350=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad
M350_SHA=c4761bd3df5769e4d0427e643ca96fd1747c82b157da84f7c5da8632d5ccc913  # out/pm/m350-sha256.txt
TEACHER="radiance-2.4.1+keptn-r3.2-8452620/m350/$M350_SHA/${M4_TPTAG:-tp2}/t1/f32/exl3i"
URL=http://127.0.0.1:18381
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
export HIP_VISIBLE_DEVICES=${M4_HIPS:-0,2} PORT=18381 MODEL=hy4-flash TOKENIZERS_PARALLELISM=false
unset ROCR_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER
for v in ${!RADIANCE_LOOP_@}; do unset "$v"; done                     # no loop variable: the T=1 path
echo "m4-gpu $STEP (stock 2.4.1 + r3.2 8452620, m350 T=1) TP2 HIP 0+2 $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "m4-gpu $STEP released $(date -Iseconds)" > $L/heavy.holder' EXIT

cool() { while [ "$(maxtemp)" -ge 81 ]; do echo "drive $(maxtemp)°C: paused $(date +%T)"; temps
           while [ "$(maxtemp)" -gt 75 ]; do sleep 60; temps; done; done; }

echo "== m4-gpu $STEP $(date)"; temps
findmnt /run/media/adam-zhang/LAB > /dev/null && findmnt /run/media/adam-zhang/SERVE > /dev/null || { echo "drive not mounted"; exit 2; }
[ "$(git -C $K rev-parse --short=7 HEAD)" = 8452620 ] || { echo "keptn is not at 8452620"; exit 2; }
for f in "$BIN" "$HOME_PORT/architectures/hyv4flash.so" "$HOME_PORT/kernels/hy4loop.so" "$YAML" "$M350" "$PY"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
(cd "$SETS" && sha256sum --quiet -c SHA256SUMS) || { echo "frozen sets fail SHA256SUMS"; exit 2; }
cd "$WT" || exit 2                                   # python -m loop_data runs from the checkout
"$PY" -m loop_data.gate2 tokenizer $WT/trainer/configs/hy4-flash-m350-mi300x.json "$TOK" > /dev/null || exit 2
BUSES=$($ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null)
echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES -> buses: $BUSES" | tee "$RUN/card-map.txt"
[ "$BUSES" = "${M4_BUSES:-03 09}" ] || { echo "card mapping is not ${M4_BUSES:-03 09}; stopping"; exit 2; }
gpu_idle || { echo "cards 03/09 busy or another radiance is running; stopping"; exit 2; }

SRV=$RUN/server-$STEP-$(date +%H%M); cool
{ echo "engine $BIN (stock v2.4.1)"; echo "keptn $(git -C $K log --oneline -1)"; echo "home $HOME_PORT"
  sha256sum "$HOME_PORT/architectures/hyv4flash.so" "$YAML"; echo "model $M350 $M350_SHA"; echo "teacher $TEACHER"
  echo "env HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES RADIANCE_HY4_ENGRAM_EPS=f32 OMP_NUM_THREADS=4 ROCM_PATH=$ROCM_PATH (no RADIANCE_LOOP_*)"
  echo "temps $(temps)"; } | tee "$RUN/run-$STEP.txt"
start_rad "$BIN" "$YAML" "$SRV" RADIANCE_HOME="$HOME_PORT" RADIANCE_HY4_ENGRAM_EPS=f32 OMP_NUM_THREADS=4 || { echo "server did not start"; exit 1; }
for b in ${M4_BUSES:-03 09}; do grep -qF "0000:$b:00.0" "$SRV/server.log" || { echo "card $b missing from the server log"; exit 1; }; done
curl -fsS --max-time 60 "$URL/graph" | python3 -I -c 'import json,sys; n=[x for x in json.load(sys.stdin).get("notes",[]) if "Hy4 loop:" in x]; print("loop note:", n or "none (T=1)"); sys.exit(1 if n else 0)' \
  || { echo "a loop note is present; this must be the T=1 path"; exit 1; }
tput() { for c in 1 8; do timeout 600 python3 -I $S/probe.py tput "$SRV" --clients $c | tail -1; done | tee -a "$RUN/tput.txt"; }
echo "== tok/s at T=1 (128-token requests) $(date +%T)" | tee -a "$RUN/tput.txt"; tput
"$PY" -m loop_data preflight --pool "$SETS/pilot-pool.jsonl" --tokenizer-dir "$TOK" --base-url "$URL" \
    --model hy4-flash --samples 100 > "$RUN/preflight-$STEP.json" || { echo "preflight failed"; tail -5 "$RUN/preflight-$STEP.json"; exit 1; }

case $STEP in
calibrate)
  for c in 1 8; do
    echo "== probe T=1 greedy, $c client(s) $(date +%T)"; t0=$(date +%s)
    "$PY" -m loop_data collect --eval --pool "$SETS/probe.jsonl" --profile hy4 --tokenizer-dir "$TOK" \
        --base-url "$URL/v1" --model hy4-flash --teacher "$TEACHER" --temperature 0 --seed 12345 --clients $c \
        --max-tokens 3072 --no-return-token-ids \
        --journal "$RUN/probe-base-c$c.sqlite3" --output "$RUN/probe-base-c$c.raw.jsonl" || { echo "probe c$c failed"; exit 1; }
    echo "probe c$c: $(( $(date +%s) - t0 )) s, $("$PY" -m loop_data.gate2 tokens "$RUN/probe-base-c$c.raw.jsonl") generated tokens" | tee -a "$RUN/tput.txt"
  done
  stop_rad; temps                                   # grading is CPU work: after the server is gone
  "$PY" -m loop_data.evaluation stability "$SETS/probe.jsonl" "$RUN/probe-base-c1.raw.jsonl" \
      "$RUN/probe-base-c8.raw.jsonl" | tee "$RUN/probe-stability.json"
  for c in 1 8; do
    "$PY" -m loop_data.evaluation score "$SETS/probe.jsonl" "$RUN/probe-base-c$c.raw.jsonl" \
        "$RUN/probe-base-c$c.graded.jsonl" > "$RUN/probe-base-c$c.metrics.json"
  done
  "$PY" -m loop_data.evaluation score "$SETS/probe.jsonl" "$RUN/probe-base-c1.raw.jsonl" "$RUN/probe-base-c1.regrade.jsonl" > /dev/null
  cmp "$RUN/probe-base-c1.graded.jsonl" "$RUN/probe-base-c1.regrade.jsonl" && echo "regrade: identical" | tee "$RUN/probe-regrade.txt" \
      || echo "regrade: SCORES CHANGED (sandbox flakiness)" | tee "$RUN/probe-regrade.txt"
  "$PY" -m loop_data.calibrate "$RUN/probe-base-c1.graded.jsonl" --heldout "$SETS/heldout.jsonl" \
      --original "$SETS" --output "$PLAN/m4-prep-v2" --tokenizer-dir "$TOK" \
      --exclude "$PLAN/m2-runner/probes.jsonl" --exclude "$PLAN/m4-prep/betterbench-exclusions.jsonl" | tee "$RUN/calibration.json"
  ;;
collect)
  BATCH_SIZE=${BATCH_SIZE:-2000}; touch "$RUN/timing.tsv"
  for n in $(seq 1 "$MAXBATCH"); do
    cool; B=$RUN/batch-$(printf %02d $(( $(grep -c . "$RUN/timing.tsv") + 1 )))
    mkdir -p "$B"; echo "== $(basename $B): $BATCH_SIZE train prompts $(date +%T)"; t0=$(date +%s)
    "$PY" -m loop_data collect --pool "$SETS/pilot-pool.jsonl" --profile hy4 --tokenizer-dir "$TOK" \
        --base-url "$URL/v1" --model hy4-flash --teacher "$TEACHER" --clients ${M4_CLIENTS:-8} --attempts 3 --timeout 600 \
        --max-tokens 1800 --no-return-token-ids --seed 20261203 --split train --max-new "$BATCH_SIZE" \
        --journal "$RUN/collection.sqlite3" --output "$RUN/raw.jsonl" | tee "$B/collect.json"
    rc=${PIPESTATUS[0]}
    printf '%s %s %s %s\n' "$(basename $B)" "$t0" "$(date +%s)" "$("$PY" -m loop_data.gate2 tokens "$RUN/raw.jsonl")" >> "$RUN/timing.tsv"
    "$PY" -m loop_data verify --input "$RUN/raw.jsonl" --output "$B/verified.jsonl" > "$B/verify.json"
    "$PY" -m loop_data tokenize --input "$B/verified.jsonl" --output-dir "$B/shards" --profile hy4 \
        --tokenizer-dir "$TOK" > "$B/tokenize.json"
    "$PY" -m loop_data.gate2 audit "$RUN/raw.jsonl" "$B/shards" > "$B/gate2.json"; arc=$?
    "$PY" -m loop_data.gate2 summary "$RUN/raw.jsonl" "$B/verified.jsonl" "$B/shards" \
        --verify-report "$B/verify.json" --timing "$RUN/timing.tsv" > "$B/SUMMARY.md"
    sed -n '3,5p' "$B/SUMMARY.md"; grep -A20 '^## Measured' "$B/SUMMARY.md" | grep -E '^\| batch|^- Overall' | tail -2
    [ "$rc" -eq 0 ] || { echo "collector exited $rc (systemic failure or terminal errors): stop and diagnose"; exit 1; }
    [ "$arc" -eq 2 ] && { echo "Gate 2 stop rule: PAUSE (see $B/gate2.json flags); server stopped for review"; exit 3; }
    python3 -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pilot_rows_met"] else 1)' "$B/gate2.json" \
      && { echo "2,600 kept train rows reached with no flags: Gate 2 evidence in $B/SUMMARY.md"; exit 0; }
  done
  echo "MAXBATCH=$MAXBATCH batches done without reaching 2,600 kept rows; re-run to continue (the journal resumes)"
  ;;
*) echo "unknown step $STEP"; exit 2;;
esac
