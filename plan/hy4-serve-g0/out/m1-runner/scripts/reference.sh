#!/usr/bin/env bash
# Code000 fork 855f2b6b build (read-only) on u3 at TP2 HIP 0+2: their probe (c1,c8,greedy), our g0 set, tok/s.
set -uo pipefail
S=$(dirname "$0"); source $S/env.sh; source $S/lib.sh
RF=$OUTD/reference; X=$RF/run; mkdir -p $X; trap stop_rad EXIT
RH=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash
echo "reference start $(date)"; temps; gpu_idle || { echo "GPUs not idle: abort"; exit 3; }
git -C $RH log --oneline -1; ls -la --time-style=full-iso $RH/build/bin/radiance | cut -c30-
export HIP_VISIBLE_DEVICES=0,2; unset RADIANCE_HY4_PIPE ROCR_VISIBLE_DEVICES RADIANCE_PROFILE_EVERY RADIANCE_LOG_STEPS RADIANCE_ARENA_RUNS RADIANCE_XS_PACE RADIANCE_XS_PACE_BYTES RADIANCE_DEBUG_ISSUE
export PATH=/opt/rocm/core-10.1/bin:$PATH
if start_rad "$RH/build/bin/radiance" "$OUTD/code000-tp2-nospec-u3.yaml" $X \
     RADIANCE_HOME=$RH/build/radiance_home ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4; then
  mem_snap
  ( cd $RF/tools && RAD_SRC=$WT/.cache/radsrc-855f2b6b timeout 1800 python3 -B probe.py $PORT $X/code000-probe.json c1,c8,greedy ); echo "code000 probe exit=$? $(date +%T)"
  export MODEL=hy4-flash G0_EFFORT=none
  timeout 900 python3 -I $S/probe.py g0 $X --reps 2 --logprobs; echo "g0 exit=$? $(date +%T)"
  timeout 600 python3 -I $S/probe.py tput $X --clients 1; timeout 600 python3 -I $S/probe.py tput $X --clients 8
  curl -sf http://127.0.0.1:$PORT/stats > $X/stats.json 2>/dev/null
  mem_snap; temps; stop_rad
else echo "FORK FAILED TO START"; fi
echo "reference end $(date)"
