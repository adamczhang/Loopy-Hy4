#!/usr/bin/env bash
# Stage 2 (run under flock heavy.lock): stock 2.4.1 + r3.1 G0 at TP2, then Code000 fork on the same probes.
set -uo pipefail
S=$(dirname "$0"); source $S/env.sh; source $S/lib.sh
R=$OUTD/stage2; mkdir -p $R; trap stop_rad EXIT
echo "stage2 start $(date)"; temps; gpu_idle || { echo "GPUs not idle: abort"; exit 3; }
export HIP_VISIBLE_DEVICES=0,2; unset RADIANCE_HY4_PIPE ROCR_VISIBLE_DEVICES
# --- stock + r3.1
X=$R/stock; echo "== stock G0 $(date +%T)"
if start_rad "$BIN/radiance" "$OUTD/g0-ram.yaml" $X RADIANCE_HOME=$G0_HOME RADIANCE_HY4_ENGRAM_EPS=f32; then
  mem_snap; export MODEL=hy4-u3
  python3 -I $S/probe.py g0 $X --reps 2 --logprobs; echo "g0 done $(date +%T)"
  python3 -I $S/probe.py code000 $X; echo "code000 done $(date +%T)"
  python3 -I $S/probe.py tput $X --clients 1; python3 -I $S/probe.py tput $X --clients 8
  mem_snap; temps; stop_rad
else echo "STOCK FAILED TO SERVE"; exit 2; fi
# --- Code000 fork (read-only use)
X=$R/fork; echo "== Code000 fork $(date +%T)"
RH=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash
git -C $RH log --oneline -1 > $X.head.txt 2>&1
if PATH=/opt/rocm/core-10.1/bin:$PATH start_rad "$RH/build/bin/radiance" "$OUTD/code000-tp2-nospec-u3.yaml" $X \
     RADIANCE_HOME=$RH/build/radiance_home ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4; then
  mem_snap; export MODEL=hy4-flash
  python3 -I $S/probe.py code000 $X; echo "code000 done $(date +%T)"
  python3 -I $S/probe.py g0 $X --reps 1 --logprobs; echo "g0 done $(date +%T)"
  python3 -I $S/probe.py tput $X --clients 1
  mem_snap; temps; stop_rad
else echo "FORK FAILED TO START"; fi
echo "stage2 end $(date)"
