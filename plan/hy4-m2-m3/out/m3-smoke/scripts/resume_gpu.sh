#!/bin/bash
# m3-smoke resume (2026-12-03 afternoon). Run from repo root; each step takes the heavy lock on its own.
# HIP 2 = bus 0000:09:00.0 = /sys/class/drm/card3.  Usage: resume_gpu.sh peak|layer11
set -uo pipefail
O=plan/hy4-m2-m3/out/m3-smoke; PY=trainer/.venv/bin/python; LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
export HIP_VISIBLE_DEVICES=2 HF_HOME=$PWD/trainer/.cache/hf TRITON_CACHE_DIR=$PWD/trainer/.cache/triton TRITON_DEFAULT_FP_FUSION=1
VRAM=/sys/class/drm/card3/device/mem_info_vram_used
sample() { while true; do echo "$(date +%s.%N),$(cat $VRAM)"; sleep 0.5; done > $1; }
case $1 in
peak)
  sample $O/logs/vram-peak.csv & S=$!
  flock -x $LOCK $PY $O/scripts/train_peak.py train --config $O/qwen-smoke.json --data $O/data/shards --steps ${STEPS:-150} \
    --checkpoint $O/runs/P/final.pt --min-tokens-per-second 1 > $O/logs/train_peak.log 2>&1; echo "peak rc=$?"
  kill $S ;;
layer11)
  sample $O/logs/vram-layer11.csv & S=$!
  flock -x $LOCK $PY $O/scripts/rad_layer11.py trainer/configs/hy4-flash-m350-mi300x.json --tokens 256 > $O/logs/rad_layer11.log 2>&1; echo "layer11 rc=$?"
  kill $S ;;
esac
