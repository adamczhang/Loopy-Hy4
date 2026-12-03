#!/usr/bin/env bash
# Loop-line evidence: the plugin's rad_note goes to the graph JSON (/graph), not the server log.
# Start each case's env, save /graph notes, stop. Run under flock -x heavy.lock.
set -uo pipefail
RUNNER=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh
ART=$RUNNER/gate1/notes; mkdir -p $ART
BUILD=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9/build
YAML=$RUNNER/code000-tp2-nospec-u3-c9e9.yaml
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
echo "m1-runner (hy4-loop-adapter) Gate 1 notes pass TP2 HIP 0+2 $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "m1-runner released $(date -Iseconds)" > $L/heavy.holder' EXIT
export HIP_VISIBLE_DEVICES=0,2 PORT=18381 MAXTRY=2 PATH=/opt/rocm/core-10.1/bin:$PATH
unset ROCR_VISIBLE_DEVICES RADIANCE_HY4_PIPE RADIANCE_LOG_STEPS RADIANCE_LOOP_GRAPH RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP \
      RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM RADIANCE_LOOP_ADAPTER
one() {
  local c=$1; shift; local out=$ART/$c; mkdir -p $out
  for w in $(seq 1 30); do gpu_idle > $out/idle.txt 2>&1 && break; sleep 2; done
  gpu_idle >> $out/idle.txt 2>&1 || { echo "$c: GPUs not idle"; return; }
  if start_rad "$BUILD/bin/radiance" "$YAML" $out RADIANCE_HOME=$BUILD/radiance_home \
       ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4 "$@"; then
    curl -fsS --max-time 60 http://127.0.0.1:$PORT/graph > $out/graph.json
    python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); l=[x for x in n if "loop" in x.lower()]; print(sys.argv[2]+": "+(" | ".join(l) if l else "no loop note")+f" ({len(n)} notes)")' $out/graph.json $c | tee $out/loopnote.txt
    rm -f $out/graph.json.gz; gzip -f $out/graph.json
  else echo "$c: start failed"; fi
  stop_rad
}
one t1-controls    RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
one t2-zero        RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
one t2-half        RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5
one t2-one         RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=1
one t3-half        RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5
one variant-layer  RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_MODE=layer
one variant-reuse  RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ROUTE=reuse
one variant-every  RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ENGRAM=every
echo "notes end $(date)"
