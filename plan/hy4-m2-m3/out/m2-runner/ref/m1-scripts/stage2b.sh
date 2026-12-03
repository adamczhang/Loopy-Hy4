#!/usr/bin/env bash
set -uo pipefail
S=$(dirname "$0"); source $S/env.sh; source $S/lib.sh
gpu_idle || exit 3
export HIP_VISIBLE_DEVICES=0,2; unset RADIANCE_HY4_PIPE ROCR_VISIBLE_DEVICES; trap stop_rad EXIT
X=$OUTD/stage2/stock-keptncfg
start_rad "$BIN/radiance" "$OUTD/g0-keptn.yaml" $X RADIANCE_HOME=$G0_HOME RADIANCE_HY4_ENGRAM_EPS=f32 && { echo LOADED; mem_snap; }
