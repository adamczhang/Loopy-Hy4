#!/usr/bin/env bash
# parity-iso desk checks (CPU only, HIP hidden): the CPU suite, then layer 0 (dense) isolated + f32 on the
# real short capture. Both under the heavy lock.
set -uo pipefail
WT=/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e
PROJECT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
OUT="$PROJECT/plan/hy4-m2-m3/out/parity-iso"
CAP="$PROJECT/plan/hy4-m2-m3/out/m3-triton"
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
PY="$PROJECT/trainer/.venv/bin/python"
cd "$WT"
export HY4_M350_RAD=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad
export PYTHONPATH="$WT/trainer/src" TRITON_CACHE_DIR="$WT/.cache/triton-m350" HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
"$PY" -I -c 'import json,sys; c=json.load(open(sys.argv[1])); c["device"]="cpu"; json.dump(c,open(sys.argv[2],"w"),indent=2)' \
    trainer/configs/hy4-flash-m350-mi300x.json "$OUT/cpu-config.json"
echo "== waiting for lock $(TZ=America/Chicago date '+%I:%M:%S %p CT')"
flock -x "$LOCK" bash -c '
  echo "== cpu-suite start $(TZ=America/Chicago date "+%I:%M:%S %p CT")"
  OMP_NUM_THREADS=16 timeout 900 "$0" -m pytest -q -rs -p no:cacheprovider trainer/tests > "$1/cpu-suite.log" 2>&1
  echo "== cpu-suite end rc=$? $(TZ=America/Chicago date "+%I:%M:%S %p CT")"; tail -3 "$1/cpu-suite.log"
  echo "== layer0-cpu start $(TZ=America/Chicago date "+%I:%M:%S %p CT")"
  OMP_NUM_THREADS=16 timeout 900 "$0" trainer/tools/m350_parity.py compare --config "$1/cpu-config.json" \
     --out "$2/capture-short-20261203-100453" --floor "$2/capture-short-f16-20261203-100453" --layerwise \
     --layers 0 --isolate-mlp --trainer-floor --report "$1/cpu-layer0.json" > /dev/null 2> "$1/cpu-layer0.err"
  echo "== layer0-cpu end rc=$? $(TZ=America/Chicago date "+%I:%M:%S %p CT")"; tail -2 "$1/cpu-layer0.err" | cut -c1-300
' "$PY" "$OUT" "$CAP"
