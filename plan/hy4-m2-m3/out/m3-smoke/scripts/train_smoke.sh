#!/bin/bash
# Run from repo root under the heavy lock. A: uninterrupted run. B: same run, SIGKILL after the step-200
# checkpoint, then --resume from it. Then export + round trip.
set -uo pipefail
O=plan/hy4-m2-m3/out/m3-smoke; PY=trainer/.venv/bin/python; LT=trainer/.venv/bin/loop-trainer
export HIP_VISIBLE_DEVICES=2 HF_HOME=$PWD/trainer/.cache/hf TRITON_CACHE_DIR=$PWD/trainer/.cache/triton
CFG=$O/qwen-smoke.json; DATA=$O/data/shards; STEPS=${STEPS:-400}; R=$O/runs; mkdir -p $R
( while true; do /opt/rocm/core-10.2/bin/rocm-smi -d 2 --showmeminfo vram --csv 2>/dev/null | tail -1 | sed "s/^/$(date +%s),/"; sleep 2; done ) > $O/logs/vram.csv &
SMP=$!
$PY $O/scripts/rmsnorm_grad.py > $O/logs/rmsnorm_grad.log 2>&1; echo "rmsnorm rc=$?"
echo "== A uninterrupted"; date
$LT train --config $CFG --data $DATA --steps $STEPS --checkpoint $R/A/final.pt --min-tokens-per-second 1 > $O/logs/trainA.log 2>&1
echo "A rc=$?"; date
echo "== B start, kill after step-200 checkpoint"
$LT train --config $CFG --data $DATA --steps $STEPS --checkpoint $R/B/final.pt --min-tokens-per-second 1 > $O/logs/trainB1.log 2>&1 &
PID=$!
until [ -f $R/B/final-step-200.pt ] || ! kill -0 $PID 2>/dev/null; do sleep 0.5; done
sleep 3; kill -KILL $PID; wait $PID; echo "B1 killed rc=$? last=$(grep -c '"step"' $O/logs/trainB1.log)"
$LT train --config $CFG --data $DATA --steps $STEPS --checkpoint $R/B/final.pt --resume $R/B/final-step-200.pt --min-tokens-per-second 1 > $O/logs/trainB2.log 2>&1
echo "B2 rc=$?"; date
$LT export --checkpoint $R/A/final.pt --output $R/A/ckpt_final.safetensors; echo "export rc=$?"
$PY $O/scripts/roundtrip.py $CFG $R/A/final.pt $R/A/ckpt_final.safetensors $DATA > $O/logs/roundtrip.log 2>&1; echo "roundtrip rc=$?"
kill $SMP
