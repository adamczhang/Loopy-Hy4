#!/usr/bin/env bash
# m2-runner GPU session (run the whole thing under flock -x heavy.lock): Step 0 (Gate 1 (a) on m350) + Step 2 sweep.
# keptn re-check: stock Radiance 2.4.1 + keptn r3.2 port (keptn/.home), m350 TP2 HIP 0+2 (buses 03+09), RADIANCE_HY4_ENGRAM_EPS=f32
# on every case. One server start per case; every server we start is stopped. Usage: m2.sh CASE... | m2.sh all
set -uo pipefail
O=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m2-runner
REF=$O/ref; S=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/m1-runner/scripts; source $S/env.sh; source $S/lib.sh
ART=$O/runs-keptn; mkdir -p $ART; touch $ART/failed
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance; KH=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.home
YAML=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/keptn-port/scripts/tp2-m350-nospec-loop.yaml
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
CORPUS=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/m1/.cache/radsrc-855f2b6b
echo "m2-runner (hy4-loop-adapter hy4-m2-m3) m350 TP2 HIP 0+2 keptn re-check $(date -Iseconds)" > $L/heavy.holder
WD=
trap 'stop_rad; [ -n "$WD" ] && kill $WD 2>/dev/null; echo "m2-runner released $(date -Iseconds)" > $L/heavy.holder' EXIT
export HIP_VISIBLE_DEVICES=0,2 PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES RADIANCE_HY4_PIPE RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE \
      RADIANCE_LOOP_ENGRAM RADIANCE_HY4_ENGRAM_EPS
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }
prog() { echo "$* $(date +%T)" > "$O/progress.txt"; echo "== $* $(date +%T)"; }
vram() { for bus in 03 09; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }
watchdog() { while sleep 2; do [ -n "$(cat $ART/.pid 2>/dev/null)" ] || continue
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); p=$(cat $ART/.pid)
  if [ "$a" -lt 1536 ] && kill -0 $p 2>/dev/null; then echo "WATCHDOG MemAvailable ${a} MiB: SIGTERM $p $(date +%T)" | tee -a $ART/watchdog.log; kill -TERM $p; fi; done; }
watchdog & WD=$!
step() { local c=$1 out=$2 n=$3; shift 3
  kill -0 "$RADPID" 2>/dev/null || { fail "$c:$n (server gone)"; return 1; }
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200; }

LOOP2="RADIANCE_LOOP_MODE=block RADIANCE_LOOP_ROUTE=fresh RADIANCE_LOOP_ENGRAM=anchor"
run_case() {  # run_case NAME "STEPS" ENV...
  local c=$1 steps=$2; shift 2; local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps) $*"; temps | tee -a $O/temps.log
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  echo "$*" > "$out/env.txt"; snap before "$out"; local t0=$(date +%s)
  if ! start_rad "$BIN" "$YAML" "$out" RADIANCE_HOME=$KH \
       OMP_NUM_THREADS=4 RADIANCE_HY4_ENGRAM_EPS=f32 "$@"; then
    fail "$c:start"; grep -hE '^E' $out/server.try*.log | sort | uniq -c | sort -rn | head -5 | cut -c1-300; stop_rad; return; fi
  echo $RADPID > $ART/.pid; echo "load $(( $(date +%s)-t0 ))s starts $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  grep -m1 -E 'model hy4-flash: loaded' "$out/server.log" | cut -c1-200
  for b in 03 09; do grep -qF "0000:$b:00.0" "$out/server.log" || { fail "$c:card-$b-missing"; : > $ART/.pid; stop_rad; return; }; done
  snap loaded "$out"
  curl -fsS --max-time 60 http://127.0.0.1:$PORT/graph > $out/graph.json && python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); l=[x for x in n if "loop" in x.lower()]; print(sys.argv[2]+": "+(" | ".join(l) if l else "no loop note")+f" ({len(n)} notes)")' $out/graph.json $c | tee $out/loopnote.txt; gzip -f $out/graph.json
  for s in $steps; do case $s in
    parity) step $c $out parity-probe bash -c "cd $REF/reference-tools && RAD_SRC=$CORPUS timeout 600 python3 -B probe.py $PORT $out/code000-probe.json c1,greedy"
            step $c $out parity-g0 timeout 300 python3 -I $S/probe.py g0 $out --reps 1 --logprobs;;
    probes) step $c $out probes timeout 1800 python3 -I $O/scripts/run_probes.py $out/probes.jsonl;;
    probes2) step $c $out probes-rep2 timeout 1800 python3 -I $O/scripts/run_probes.py $out/probes-rep2.jsonl;;
    tput1)  step $c $out tput1 timeout 300 python3 -I $S/probe.py tput $out --clients 1;;
  esac; done
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  snap end "$out"; grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  : > $ART/.pid; stop_rad; temps | tee -a $O/temps.log
  for f in $out/probes.jsonl $out/probes-rep2.jsonl; do [ -s $f ] && python3 -I $O/scripts/score.py grade $f; done
}

case_() { case $1 in
  s0-stock) run_case s0-stock "parity";;
  s0-t1)    run_case s0-t1    "parity" RADIANCE_LOOP_PASSES=1;;
  base)     run_case base     "probes probes2 tput1";;
  c11-l1)   run_case c11-l1   "probes tput1" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_CORE=11-20 RADIANCE_LOOP_DAMP=1 $LOOP2;;
  c11-l05)  run_case c11-l05  "probes tput1" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_CORE=11-20 RADIANCE_LOOP_DAMP=0.5 $LOOP2;;
  c21-l1)   run_case c21-l1   "probes tput1" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_CORE=21-30 RADIANCE_LOOP_DAMP=1 $LOOP2;;
  c21-l05)  run_case c21-l05  "probes tput1" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_CORE=21-30 RADIANCE_LOOP_DAMP=0.5 $LOOP2;;
  t3-*)     local core=${1#t3-}; core=${core%-l*}; local lam=${1##*-l}; [ "$lam" = 05 ] && lam=0.5
            run_case $1 "probes tput1" RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_CORE=$core RADIANCE_LOOP_DAMP=$lam $LOOP2;;
  pick-t3)  local best; best=$(python3 -I $O/scripts/analyze.py pick) && { echo "T=3 pick: $best"; case_ "$best"; };;
  *) echo "unknown case $1";;
esac; }

echo "m2 start $(date) cases: $*"; git -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn log --oneline -1; temps
[ "$1" = all ] && set -- base c11-l1 c11-l05 t3-11-20-l05
for c in "$@"; do case_ $c; done
prog "done"; echo "m2 end $(date); failed: $(wc -l < $ART/failed)"; cat $ART/failed
