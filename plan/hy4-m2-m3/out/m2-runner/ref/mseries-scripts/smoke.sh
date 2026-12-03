#!/usr/bin/env bash
# mseries-serve GPU smoke: keptn EXL3-V3 m350 (and m410) on our fork build de153052 (c9e93c74 + loop), TP2 HIP 0+2.
# Same config, probes and env as m1-runner Gate 1, with only the model path changed. Run under flock -x heavy.lock.
# Usage: smoke.sh CASE...   cases: m350-stock m350-t1c m350-t2z m410-stock
set -uo pipefail
RUNNER=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh
O=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/mseries-serve
ART=$O/runs; mkdir -p $ART; touch $ART/failed
BUILD=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9/build
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
CORPUS=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/m1/.cache/radsrc-855f2b6b
echo "mseries-serve (hy4-loop-adapter) m-series smoke TP2 HIP 0+2 $(date -Iseconds)" > $L/heavy.holder
WD=
trap 'stop_rad; [ -n "$WD" ] && kill $WD 2>/dev/null; echo "mseries-serve released $(date -Iseconds)" > $L/heavy.holder' EXIT
export HIP_VISIBLE_DEVICES=0,2 PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
export PATH=/opt/rocm/core-10.1/bin:$PATH
unset ROCR_VISIBLE_DEVICES RADIANCE_HY4_PIPE RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }
vram() { for bus in 03 09; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }
# RAM watchdog: if MemAvailable < 1.5 GiB while our server runs, stop it (protects the host from OOM).
watchdog() { while sleep 2; do [ -n "$(cat $ART/.pid 2>/dev/null)" ] || continue
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); p=$(cat $ART/.pid)
  if [ "$a" -lt 1536 ] && kill -0 $p 2>/dev/null; then echo "WATCHDOG MemAvailable ${a} MiB: SIGTERM $p $(date +%T)" | tee -a $ART/watchdog.log; kill -TERM $p; fi; done; }
watchdog & WD=$!
step() { local c=$1 out=$2 n=$3; shift 3
  kill -0 "$RADPID" 2>/dev/null || { fail "$c:$n (server gone)"; return 1; }
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200; }
run_case() {  # run_case NAME TIER "STEPS" ENV...
  local c=$1 tier=$2 steps=$3; shift 3; local out=$ART/$c; mkdir -p "$out"
  echo "== case $c ($tier: $steps) $(date +%T)"; temps
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"; local t0=$(date +%s)
  if ! start_rad "$BUILD/bin/radiance" "$O/scripts/fork-tp2-nospec-$tier.yaml" "$out" RADIANCE_HOME=$BUILD/radiance_home \
       ROCM_PATH=/opt/rocm/core-10.1 LD_LIBRARY_PATH= OMP_NUM_THREADS=4 "$@"; then
    fail "$c:start"; grep -E '^E' $out/server.try*.log | sort | uniq -c | sort -rn | head -5 | cut -c1-300; stop_rad; return; fi
  echo $RADPID > $ART/.pid; echo "load $(( $(date +%s)-t0 ))s" >> "$out/steps.log"
  grep -m1 -E 'model hy4-flash: loaded' "$out/server.log"
  snap loaded "$out"
  curl -fsS --max-time 60 http://127.0.0.1:$PORT/graph > $out/graph.json && python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); l=[x for x in n if "loop" in x.lower()]; print(sys.argv[2]+": "+(" | ".join(l) if l else "no loop note")+f" ({len(n)} notes)")' $out/graph.json $c | tee $out/loopnote.txt; gzip -f $out/graph.json
  for s in $steps; do case $s in
    parity) step $c $out parity-probe bash -c "cd $RUNNER/reference/tools && RAD_SRC=$CORPUS timeout 600 python3 -B probe.py $PORT $out/code000-probe.json c1,greedy"
            step $c $out parity-g0 timeout 300 python3 -I $S/probe.py g0 $out --reps 1 --logprobs;;
    tput1)  step $c $out tput1 timeout 300 python3 -I $S/probe.py tput $out --clients 1;;
  esac; done
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  snap end "$out"; grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  : > $ART/.pid; stop_rad; temps
}
echo "smoke start $(date) cases: $*"; git -C $BUILD/.. log --oneline -1
for c in "$@"; do case $c in
  m350-stock) run_case m350-stock m350 "parity tput1";;
  m350-t1c)   run_case m350-t1c   m350 "parity tput1" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1;;
  m350-t2z)   run_case m350-t2z   m350 "parity tput1" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0;;
  m410-stock) run_case m410-stock m410 "tput1";;
  m410-par)   run_case m410-par   m410 "parity";;
  m450-stock) run_case m450-stock m450 "parity tput1";;
esac; done
echo "smoke end $(date); failed: $(wc -l < $ART/failed)"; cat $ART/failed
