#!/usr/bin/env bash
# Gate 1 GPU lane for the Hy4 loop port (de153052 on c9e93c74). Run the whole thing under flock -x heavy.lock.
# gpu-check.md cases with RECHECK fixes: R1 (a failing step is recorded in $ART/failed, the case's server is
# stopped and the lane carries on; mixed suite last), R2 (mixed + resume also on controls T=1),
# R3 (teacher-forced re-feed on controls and T=2 λ=0.5), R5 (pause at 81°C, resume at 75°C), one start retry.
set -uo pipefail
RUNNER=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh
ART=$RUNNER/gate1; GS=$ART/scripts; mkdir -p "$ART"; : > "$ART/failed"
BUILD=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9/build
YAML=$RUNNER/code000-tp2-nospec-u3-c9e9.yaml
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
echo "m1-runner (hy4-loop-adapter) Gate 1 build + TP2 HIP 0+2 $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "m1-runner released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "gate1 start $(date)"; temps
git -C $BUILD/.. log --oneline -1
# --- build check (CPU lane, nothing on the GPUs)
prog "build: ninja -j32"
gpu_idle || { echo "GPUs not idle before build: abort"; exit 3; }
( export PATH=/opt/rocm/core-10.1/bin:$PATH ROCM_PATH=/opt/rocm/core-10.1 \
         CCACHE_DIR=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.cache/ccache
  ninja -C $BUILD -j32 > $ART/build.log 2>&1 ); rc=$?
echo "build rc=$rc: $(tail -1 $ART/build.log | cut -c1-150)"; [ $rc = 0 ] || { fail build; exit 2; }

export HIP_VISIBLE_DEVICES=0,2 PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
export PATH=/opt/rocm/core-10.1/bin:$PATH
unset ROCR_VISIBLE_DEVICES RADIANCE_HY4_PIPE RADIANCE_PROFILE_EVERY RADIANCE_LOG_STEPS RADIANCE_ARENA_RUNS \
      RADIANCE_XS_PACE RADIANCE_XS_PACE_BYTES RADIANCE_DEBUG_ISSUE RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE \
      RADIANCE_LOOP_ENGRAM
CORPUS=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/m1/.cache/radsrc-855f2b6b

vram() { for bus in 03 09; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }

step() {  # step CASE OUT NAME CMD...
  local c=$1 out=$2 n=$3; shift 3
  if ! kill -0 "$RADPID" 2>/dev/null; then fail "$c:$n (server gone)"; return 1; fi
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200
}

run_case() {  # run_case NAME "STEPS" ENV...
  local c=$1 steps=$2; shift 2
  local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps)"
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"
  if ! start_rad "$BUILD/bin/radiance" "$YAML" "$out" RADIANCE_HOME=$BUILD/radiance_home \
       ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4 "$@"; then
    fail "$c:start"; stop_rad; return; fi
  echo "starts: $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  grep -m1 -E 'model hy4-flash: loaded' "$out/server.log"
  for b in 03 09; do grep -qF "card 0000:$b:00.0" "$out/server.log" || fail "$c:card-$b-missing"; done
  grep -F 'Hy4 loop:' "$out/server.log" | head -2 > "$out/loopline.txt"
  case $c in
    t2-zero) grep -qF 'Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor' "$out/server.log" || fail "$c:loopline";;
    t2-*|t3-*|variant-*|mixed-t2*) [ -s "$out/loopline.txt" ] || fail "$c:loopline";;
    stock|t1|t1-controls|mixed-controls) [ -s "$out/loopline.txt" ] && fail "$c:unexpected-loopline";;
  esac
  snap loaded "$out"
  for s in $steps; do case $s in
    parity) step $c $out parity-probe bash -c "cd $RUNNER/reference/tools && RAD_SRC=$CORPUS timeout 600 python3 -B probe.py $PORT $out/code000-probe.json c1,greedy"
            step $c $out parity-g0 timeout 300 python3 -I $S/probe.py g0 $out --reps 1 --logprobs;;
    det)    step $c $out det-g0 timeout 400 python3 -I $S/probe.py g0 $out --reps 2 --logprobs;;
    tput1)  step $c $out tput1 timeout 300 python3 -I $S/probe.py tput $out --clients 1;;
    resume) step $c $out resume timeout 600 python3 -I $GS/checks.py resume $out;;
    refeed) step $c $out refeed timeout 1200 python3 -I $GS/checks.py refeed $out;;
    mixed)  step $c $out mixed timeout 400 python3 -B $GS/mixed.py $out;;
    smoke)  for i in 1 2; do step $c $out smoke-$i bash -c "curl -fsS --max-time 60 -H 'Content-Type: application/json' --data '{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three rivers.\"}],\"temperature\":0,\"max_tokens\":16,\"reasoning_effort\":\"none\"}' http://127.0.0.1:$PORT/v1/chat/completions > $out/smoke-$i.json && python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1]))[\"choices\"][0]; assert c[\"message\"][\"content\"] and c[\"finish_reason\"]; print(repr(c[\"message\"][\"content\"]))' $out/smoke-$i.json"; done;;
  esac; done
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  snap end "$out"; grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  stop_rad; temps
}

run_case stock          "parity tput1"
run_case t1             "parity"                   RADIANCE_LOOP_PASSES=1
run_case t1-controls    "parity tput1 resume refeed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
run_case t2-zero        "parity tput1"             RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
run_case t2-half        "det tput1 resume refeed"  RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5
run_case t2-one         "det"                      RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=1
run_case t3-half        "det tput1"                RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5
run_case variant-layer  "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_MODE=layer
run_case variant-reuse  "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ROUTE=reuse
run_case variant-every  "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ENGRAM=every
run_case mixed-controls "mixed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1 RADIANCE_LOG_STEPS=1
run_case mixed-t2-half  "mixed" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOG_STEPS=1
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"; echo "gate1 end $(date)"
