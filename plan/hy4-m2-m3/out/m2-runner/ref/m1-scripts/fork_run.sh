#!/usr/bin/env bash
# fork_run.sh BUILD_DIR OUTDIR [SRC_FOR_CORPUS]: u3 TP2 HIP 0+2 on a fork build; their probe (c1,c8,greedy), g0 set, tok/s.
set -uo pipefail
S=$(dirname "$0"); source $S/env.sh; source $S/lib.sh
B=$1; RF=$2; X=$RF/run; CORPUS=${3:-$WT/.cache/radsrc-855f2b6b}; mkdir -p $X; trap stop_rad EXIT
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
echo "m1-runner (hy4-loop-adapter) u3 TP2 HIP 0+2 on $B $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "m1-runner released $(date -Iseconds)" > $L/heavy.holder' EXIT
echo "run start $(date) bin=$B/bin/radiance"; temps; gpu_idle || { echo "GPUs not idle: abort"; exit 3; }
git -C $B/.. log --oneline -1 2>/dev/null
export HIP_VISIBLE_DEVICES=0,2; unset RADIANCE_HY4_PIPE ROCR_VISIBLE_DEVICES RADIANCE_PROFILE_EVERY RADIANCE_LOG_STEPS RADIANCE_ARENA_RUNS RADIANCE_XS_PACE RADIANCE_XS_PACE_BYTES RADIANCE_DEBUG_ISSUE
export PATH=/opt/rocm/core-10.1/bin:$PATH
if start_rad "$B/bin/radiance" "${CFG:-$OUTD/code000-tp2-nospec-u3.yaml}" $X \
     RADIANCE_HOME=$B/radiance_home ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4; then
  grep -m2 -E 'model hy4-flash: (ready|loaded)' $X/server.log
  mem_snap
  ( cd $OUTD/reference/tools && RAD_SRC=$CORPUS timeout 1800 python3 -B probe.py $PORT $X/code000-probe.json c1,c8,greedy ); echo "code000 probe exit=$? $(date +%T)"
  export MODEL=hy4-flash G0_EFFORT=none
  timeout 900 python3 -I $S/probe.py g0 $X --reps 2 --logprobs; echo "g0 exit=$? $(date +%T)"
  timeout 600 python3 -I $S/probe.py tput $X --clients 1; timeout 600 python3 -I $S/probe.py tput $X --clients 8
  mem_snap; temps; stop_rad
else echo "FAILED TO START"; fi
echo "starts: $(ls $X/server.try*.log | wc -l)"; echo "run end $(date)"
