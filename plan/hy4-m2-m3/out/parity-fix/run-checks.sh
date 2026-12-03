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
STAMP=20261203-100453
FIX="$OUT/../parity-fix"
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
step() { echo "== $1 start $(TZ=America/Chicago date '+%I:%M:%S %p CT')"; }
done_() { echo "== $1 end rc=$2 $(TZ=America/Chicago date '+%I:%M:%S %p CT')"; }
export HY4_RAD_DECODE_DUMP="$DUMP_BUILD/rad-decode-dump"

step cpu-suite; temps
set +e
flock -x "$LOCK" env HIP_VISIBLE_DEVICES= OMP_NUM_THREADS=16 timeout 900 "$PY" -m pytest -q -rs trainer/tests 2>&1 | tail -25
done_ cpu-suite "${PIPESTATUS[0]}"

step b; temps && cards 0 03 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 HY4_REQUIRE_GPU=1 timeout 600 "$PY" -m pytest -q -rs \
    trainer/tests/test_rad_device.py -k 'inventory or matches_reference' 2>&1 | tail -15
done_ b "${PIPESTATUS[0]}"

step d-short; temps && cards 0 03 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 timeout 600 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SHORT" --floor "$SHORT_F16" --layerwise > "$FIX/d-short.json" 2> "$FIX/d-short.err"
done_ d-short $?; tail -3 "$FIX/d-short.err" | cut -c1-300

step d-long; temps && cards 0 03 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 timeout 600 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SWA" --floor "$SWA_F16" --layerwise > "$FIX/d-long.json" 2> "$FIX/d-long.err"
done_ d-long $?; tail -3 "$FIX/d-long.err" | cut -c1-300

step e; temps && cards 0 03 || exit 1
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 timeout 600 "$PY" trainer/tools/m350_train_check.py \
    --config "$CFG" --local-capture "$SHORT" --passes 3 > "$FIX/train-local.jsonl" 2> "$FIX/train-local.err"
done_ e $?; tail -3 "$FIX/train-local.err" | cut -c1-300
temps
