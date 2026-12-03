#!/usr/bin/env bash
# PM: RUNBOOK setup + (b)-(e) in order, each GPU step under the heavy lock. Stops at the first failing step.
cd /home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e
set -euo pipefail
findmnt /run/media/adam-zhang/LAB
findmnt /run/media/adam-zhang/SERVE
PROJECT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
OUT="$PROJECT/plan/hy4-m2-m3/out/m3-triton"
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
PY="$PROJECT/trainer/.venv/bin/python"
CFG="$PWD/trainer/configs/hy4-flash-m350-mi300x.json"
RAD=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad
STAMP=$(date +%Y%m%d-%H%M%S)
SHORT="$OUT/capture-short-$STAMP"   SHORT_F16="$OUT/capture-short-f16-$STAMP"
SWA="$OUT/capture-swa-$STAMP"       SWA_F16="$OUT/capture-swa-f16-$STAMP"
DUMP_BUILD="$PWD/.cache/rad-decode-build"
export HY4_M350_RAD="$RAD" PYTHONPATH="$PWD/trainer/src"
export TRITON_CACHE_DIR="$PWD/.cache/triton-m350" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES

temps() {
    for h in /sys/class/hwmon/hwmon*; do
        if [[ "$(cat "$h/name")" == nvme ]]; then
            local temp
            temp=$(cat "$h/temp1_input")
            printf '%s %s°C\n' "$(xargs < "$h/device/model")" "$((temp / 1000))"
            (( temp < 81000 )) || return 1
        fi
    done
}
cards() {  # cards "0,2" "03 09"
    local buses
    buses=$(HIP_VISIBLE_DEVICES=$1 "$PY" -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))')
    echo "HIP_VISIBLE_DEVICES=$1 -> buses $buses"
    [[ "$buses" == "$2" ]]
}
temps
echo "== block 1 done $(date +%T)"
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 HY4_REQUIRE_GPU=1 HY4_RAD_DECODE_DUMP="$DUMP_BUILD/rad-decode-dump" \
    "$PY" -m pytest -q -rs trainer/tests/test_rad_device.py -k 'inventory or matches_reference'
echo "== block 3 done $(date +%T)"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SHORT"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SHORT_F16"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SWA" --long --prompt-file "$OUT/swa-prompt.txt"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SWA_F16" --long --prompt-file "$OUT/swa-prompt.txt"
for d in "$SHORT" "$SHORT_F16" "$SWA" "$SWA_F16"; do CONFIG_CHECK_ONLY=1 bash "$OUT/capture-tp2.sh" "$d"; done
pgrep -fa '[/]bin/radiance' && { echo "a Radiance server is running; ask the PM"; exit 1; }
temps && cards 0,2 "03 09"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 bash "$OUT/capture-tp2.sh" "$SHORT"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 CAPTURE_MOE_MODE=f16 bash "$OUT/capture-tp2.sh" "$SHORT_F16"
temps
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 bash "$OUT/capture-tp2.sh" "$SWA"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 CAPTURE_MOE_MODE=f16 bash "$OUT/capture-tp2.sh" "$SWA_F16"
echo "== block 4 done $(date +%T)"
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SHORT" --floor "$SHORT_F16" --layerwise
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SWA" --floor "$SWA_F16" --layerwise
echo "== block 5 done $(date +%T)"
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_train_check.py \
    --config "$CFG" --local-capture "$SHORT" --passes 3 \
    > "$OUT/train-local-$STAMP.jsonl"
echo "== block 6 done $(date +%T)"
echo "ALL DONE $(date +%T)"
