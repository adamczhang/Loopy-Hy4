#!/usr/bin/env bash
# PM: parity-iso GPU step (HIP 0 only, ~10 min), each step under the heavy lock. Runs from the parity-iso worktree state.
#  a) all 42 layers layer-wise: isolated MLP on the engine's ffn_in (detail layers 0,1,2,5,11,21,31,41) and each
#     layer rerun in f32 (trainer BF16-vs-f32 floor; layer 0 fully f32, routed experts stay BF16). Gate unchanged.
#  c) chained short run: trainer fed its own output from the embedding (drift at 11 and the head vs the e2e floor).
cd /home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e
set -uo pipefail
findmnt /run/media/adam-zhang/LAB >/dev/null && findmnt /run/media/adam-zhang/SERVE >/dev/null || exit 1
PROJECT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
CAP="$PROJECT/plan/hy4-m2-m3/out/m3-triton"   OUT="$PROJECT/plan/hy4-m2-m3/out/parity-iso"
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
PY="$PROJECT/trainer/.venv/bin/python"
CFG="$PWD/trainer/configs/hy4-flash-m350-mi300x.json"
SHORT="$CAP/capture-short-20261203-100453"   SHORT_F16="$CAP/capture-short-f16-20261203-100453"
export HY4_M350_RAD=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad
export PYTHONPATH="$PWD/trainer/src" TRITON_CACHE_DIR="$PWD/.cache/triton-m350" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
temps() { for h in /sys/class/hwmon/hwmon*; do [[ "$(cat $h/name)" == nvme ]] || continue
    t=$(cat $h/temp1_input); printf '%s %s°C\n' "$(xargs < $h/device/model)" $((t / 1000)); (( t < 81000 )) || return 1; done; }
card0() { b=$(HIP_VISIBLE_DEVICES=0 "$PY" -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))')
    echo "HIP_VISIBLE_DEVICES=0 -> bus $b"; [[ "$b" == 03 ]]; }
now() { TZ=America/Chicago date '+%I:%M:%S %p CT'; }

echo "== a start $(now)"; temps && card0 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 timeout 900 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SHORT" --floor "$SHORT_F16" --layerwise --isolate-mlp --trainer-floor \
    --report "$OUT/iso-short.json" > /dev/null 2> "$OUT/iso-short.err"
echo "== a end rc=$? $(now)"; tail -2 "$OUT/iso-short.err" | cut -c1-300

echo "== c start $(now)"; temps && card0 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 timeout 900 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SHORT" --floor "$SHORT_F16" --chained \
    --report "$OUT/chained-short.json" > /dev/null 2> "$OUT/chained-short.err"
echo "== c end rc=$? $(now)"; tail -2 "$OUT/chained-short.err" | cut -c1-300
"$PY" -I "$OUT/summarize.py" "$OUT/iso-short.json" "$OUT/chained-short.json" | tee "$OUT/gpu-summary.md"
temps
