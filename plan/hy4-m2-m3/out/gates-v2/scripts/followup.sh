#!/usr/bin/env bash
# hy4-loop: Gate S follow-up cases (gates-v2). A copy of tp4-gates/scripts/tp4-gates.sh (lock, holder note, foreign-server
# refusal, card map, temps, stop every server) cut down to the cases DIAG.md section 5 asks for:
#   t3-half-sabotage  T=3 lambda=0.5, DFly2 with the sabotage drafter: compared bit for bit (tokens and every top-5
#                     logprob) with the base run's t3-half-spec. Closes the T=3 rollback check.
#   stock-spec-fu     stock (pristine r3.2) with DFly2: rshort, the stock calibration of the refeed tie, plus gshort as
#                     a cross-start control (it must reproduce the base run's stock-spec greedy-short bit for bit).
#   t2-half-ngram     prompt lookup with glong added (informational; NGRAM=0 skips it).
#   t3-half-spec      only when the base run has no t3-half-spec greedy-short/long.
# The originals (tp4-gates.sh, spec-check.sh, their verdicts) are not edited. The fixed spec-metrics.py is called in
# place from tp4-gates/scripts (sha256 recorded); spec-probe.py in place from loop-spec/scripts.
#
# Run it plainly after the PM's GPU lane go:   bash followup.sh
#   TP=4 (default) | 2      TP4: HIP 0,1,2,3 (buses 03 06 09 20), base tp4-gates/gpu, YAMLs tp4-gates/scripts
#                           TP2: HIP 0,2 (buses 03 09), base loop-spec/gpu-fixed, YAMLs loop-spec/scripts
#   NGRAM=1 (default) | 0   run the prompt-lookup case (about 3 min)
#   RREFEED=1 (default) | 0 add rshort rlong to t3-half-sabotage (about 1 min; DIAG: not independent evidence)
#   ART=<dir> BASE=<dir>    output folder (default ../gpu-tp$TP) and base run folder
# It takes the heavy lock itself, then writes the holder note; under a parent `flock -x heavy.lock` it does not
# take it again. It refuses to start beside a radiance server it did not start, and stops every server it starts.
set -uo pipefail
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
held_by_parent() {  # an ancestor is `flock ... heavy.lock ...`
  local p=$PPID
  while [ "${p:-1}" -gt 1 ]; do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "flock.*$L/heavy.lock" && return 0
    p=$(awk '/^PPid:/{print $2}' /proc/$p/status 2>/dev/null); done
  return 1
}
if [ -z "${HELD:-}" ]; then
  if held_by_parent; then export HELD=1
  else echo "waiting for the heavy lock $(date +%T)"; exec env HELD=1 flock -x "$L/heavy.lock" bash "$0" "$@"; fi
fi
# Holding the lock. Never stop a server this script did not start: if one runs, stop here.
if pgrep -af '^[^ ]*/bin/radiance( |$)'; then echo "a radiance server is running (not ours); stopping"; exit 2; fi

TP=${TP:-4} NGRAM=${NGRAM:-1} RREFEED=${RREFEED:-1}
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
OUT=$ROOT/plan/hy4-m2-m3/out
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, start_rad, stop_rad, mem_snap (gpu_idle redefined below)
HERE=$(cd "$(dirname "$0")" && pwd)
LS=$OUT/loop-spec/scripts                                  # spec-probe.py (read-only, called in place)
TG=$OUT/tp4-gates/scripts                                  # fixed spec-metrics.py (read-only, called in place)
case $TP in
  4) HIP=0,1,2,3 BUSES="03 06 09 20" YD=$TG P=tp4 BASE=${BASE:-$OUT/tp4-gates/gpu};;
  2) HIP=0,2     BUSES="03 09"       YD=$LS P=tp2 BASE=${BASE:-$OUT/loop-spec/gpu-fixed};;
  *) echo "TP must be 4 or 2"; exit 2;;
esac
NB=$(wc -w <<< "$BUSES")
ART=${ART:-$HERE/../gpu-tp$TP}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_SPEC=$K/.home-spec HOME_STOCK=$K/.home-stock
Y_SPEC=$YD/$P-m350-spec.yaml Y_SPEC_LOOP=$YD/$P-m350-spec-loop.yaml Y_NGRAM_LOOP=$YD/$P-m350-ngram-loop.yaml
echo "gates-v2 follow-up (Gate S, m350) TP$TP HIP $HIP $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "gates-v2 follow-up released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "gates-v2 follow-up start $(date) TP=$TP NGRAM=$NGRAM RREFEED=$RREFEED BASE=$BASE"; temps
git -C $K/.worktrees/spec log --oneline -1; git -C $K/.worktrees/spec status --short | head -20
for f in "$BIN" "$HOME_SPEC/architectures/hyv4flash.so" "$HOME_STOCK/architectures/hyv4flash.so" \
         "$HOME_SPEC/kernels/hy4loop.so" "$Y_SPEC" "$Y_SPEC_LOOP" "$Y_NGRAM_LOOP" "$LS/spec-probe.py" \
         "$TG/spec-metrics.py" "$HERE/verdict-v2.py"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
[ -d "$BASE" ] || { echo "missing base run $BASE"; exit 2; }
for f in "$Y_SPEC" "$Y_SPEC_LOOP" "$Y_NGRAM_LOOP"; do
  grep -qE '^\s*num-speculative-tokens:\s*[0-9]+' "$f" || { echo "$f does not pin num-speculative-tokens"; exit 2; }
  grep -qE "^\s*tp:\s*$TP\s*$" "$f" || { echo "$f is not tp: $TP"; exit 2; }; done
# The same .so files as the base run (the verdict compares this file with the base's so.sha256).
sha256sum $HOME_SPEC/architectures/hyv4flash.so $HOME_STOCK/architectures/hyv4flash.so \
          $LS/spec-probe.py $TG/spec-metrics.py | tee "$ART/so.sha256"

export PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER RADIANCE_HY4_DFLY RADIANCE_HY4_DFLY_SABOTAGE
CORPUS=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
export RAD_SRC=$CORPUS                                     # spec-probe.py's long prompts read it
[ -d "$CORPUS" ] || { echo "missing corpus $CORPUS"; exit 2; }
# Card map before anything starts. HIP 4 is the iGPU: never used.
B4=$(HIP_VISIBLE_DEVICES=$HIP $ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null)
echo "HIP $HIP -> buses: $B4" | tee "$ART/card-map.txt"
[ "$B4" = "$BUSES" ] || { echo "card mapping is not $BUSES; stopping"; exit 2; }

gpu_idle() {  # every card of this TP idle: low busy, low VRAM, no other radiance
  local ok=0 d
  for d in $BUSES; do P=/sys/bus/pci/devices/0000:$d:00.0
    local b=$(cat $P/gpu_busy_percent) v=$(( $(cat $P/mem_info_vram_used)/1048576 ))
    echo "card $d busy=$b% vram=${v}MiB"; { [ "$b" -le 10 ] && [ "$v" -le 2048 ]; } || ok=1; done
  pgrep -af '^[^ ]*/bin/radiance( |$)' && ok=1
  return $ok
}
vram() { for bus in $BUSES; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }
step() {  # step CASE OUT NAME CMD...
  local c=$1 out=$2 n=$3; shift 3
  if ! kill -0 "$RADPID" 2>/dev/null; then fail "$c:$n (server gone)"; return 1; fi
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200
}
notes() {  # the plugin's rad_note lines from /graph: the loop line
  curl -fsS --max-time 60 "http://127.0.0.1:$PORT/graph" > "$1/graph.json" 2>/dev/null || { echo "no /graph" > "$1/loopline.txt"; return; }
  python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); print("\n".join(x for x in n if "Hy4 loop:" in x))' \
      "$1/graph.json" > "$1/loopline.txt"; gzip -f "$1/graph.json"
}
SM="python3 -I $TG/spec-metrics.py"   # the fixed copy (sums each labelled _total counter)
SP="python3 -I $LS/spec-probe.py"

run_case() {  # run_case NAME HOME YAML SPEC(dfly2|ngram) "STEPS" ENV...
  local c=$1 home=$2 yaml=$3 spec=$4 steps=$5; shift 5
  local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps)"
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"
  echo "home=$home yaml=$yaml HIP_VISIBLE_DEVICES=$HIP spec=$spec env=$*" > "$out/case.txt"
  if ! start_rad "$BIN" "$yaml" "$out" HIP_VISIBLE_DEVICES=$HIP RADIANCE_HOME="$home" RADIANCE_HY4_ENGRAM_EPS=f32 \
       OMP_NUM_THREADS=4 "$@"; then fail "$c:start"; stop_rad; return; fi
  echo "starts: $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  for b in $BUSES; do grep -qE "card 0000:$b:00.0 +rank [0-9]" "$out/server.log" || { fail "$c:card-$b-not-serving"; stop_rad; return; }; done
  [ "$(grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank' "$out/server.log" | sort -u | wc -l)" = "$NB" ] || { fail "$c:extra-card-serving"; stop_rad; return; }
  grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank [0-9]+' "$out/server.log" | sort -u > "$out/ranks.txt"
  grep -E "speculation:|DFly2|hyv4flash: .*refus" "$out/server.log" | cut -c1-300 > "$out/spec-line.txt"
  notes "$out"
  case $c in
    t2-*|t3-*) grep -qF 'Hy4 loop:' "$out/loopline.txt" || fail "$c:loopline";;
    *) grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";;
  esac
  case $spec in
    ngram) grep -qF "prompt lookup only (--spec-ngram 5)" "$out/spec-line.txt" || fail "$c:not-prompt-lookup"
           grep -qF "'dfly2' proposes" "$out/spec-line.txt" && fail "$c:dfly2-served";;
    dfly2) grep -q "'dfly2' proposes 5" "$out/spec-line.txt" || fail "$c:dfly2-not-served";;
  esac
  snap loaded "$out"
  step $c $out metrics-0 $SM snap $out start
  for s in $steps; do case $s in
    parity) step $c $out parity-probe bash -c "cd $RUNNER/reference/tools && RAD_SRC=$CORPUS timeout 900 python3 -B probe.py $PORT $out/code000-probe.json c1,greedy"
            step $c $out parity-g0 timeout 400 python3 -I $S/probe.py g0 $out --reps 1 --logprobs;;
    det)    step $c $out det-g0 timeout 600 python3 -I $S/probe.py g0 $out --reps 2 --logprobs;;
    tput1)  step $c $out metrics-t0 $SM snap $out tput-start
            step $c $out tput1 timeout 300 python3 -I $S/probe.py tput $out --clients 1
            step $c $out metrics-t1 $SM snap $out tput-end
            step $c $out accept-tput $SM delta $out tput-start tput-end;;
    gshort) step $c $out greedy-short timeout 900 $SP greedy $out short;;
    glong)  step $c $out metrics-l0 $SM snap $out long-start
            step $c $out greedy-long timeout 900 $SP greedy $out long
            step $c $out metrics-l1 $SM snap $out long-end
            step $c $out accept-long $SM delta $out long-start long-end;;
    rshort) step $c $out refeed-short timeout 1500 $SP refeed $out short;;
    rlong)  step $c $out refeed-long timeout 1500 $SP refeed $out long;;
  esac; done
  step $c $out metrics-end $SM snap $out end
  step $c $out accept-all $SM delta $out start end
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  snap end "$out"; grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  stop_rad; temps
}

LOOP2H="RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5"
LOOP3H="RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5"
SAB="RADIANCE_HY4_DFLY_SABOTAGE=1"
RS=""; [ "$RREFEED" = 1 ] && RS=" rshort rlong"

# Stock with DFly2: the refeed-tie calibration (rshort) and a cross-start control (gshort == the base stock-spec's).
run_case stock-spec-fu     $HOME_STOCK $Y_SPEC      dfly2 "gshort rshort"
# T=3 spec, only when the base run lacks it (same steps as the TP4 driver's t3-half-spec).
if [ ! -s "$BASE/t3-half-spec/greedy-short.json" ] || [ ! -s "$BASE/t3-half-spec/greedy-long.json" ]; then
  echo "base has no t3-half-spec greedy artifacts: running it"
  run_case t3-half-spec    $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity det tput1 gshort glong rshort rlong" $LOOP3H
fi
# T=3 rejection storm: compared bit for bit with t3-half-spec.
run_case t3-half-sabotage  $HOME_SPEC  $Y_SPEC_LOOP dfly2 "gshort glong$RS" $LOOP3H $SAB
# Prompt lookup with the long leg (informational).
if [ "$NGRAM" = 1 ]; then
  run_case t2-half-ngram   $HOME_SPEC  $Y_NGRAM_LOOP ngram "parity tput1 gshort glong rshort rlong" $LOOP2H RADIANCE_HY4_DFLY=0
fi
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
python3 -I $HERE/verdict-v2.py --tp $TP "$BASE" "$ART" | tee "$ART/verdict-v2.txt"
echo "gates-v2 follow-up end $(date)"
