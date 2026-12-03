#!/usr/bin/env bash
# hy4-loop: Gate 1 and Gate S at TP4 (HIP 0,1,2,3 = buses 03 06 09 20; never HIP 4), stock Radiance v2.4.1 + keptn r3.2,
# m350. One driver, one lock hold. TP4 copies of keptn-port/scripts/gate1-keptn.sh (Gate 1) and
# loop-spec/scripts/spec-check.sh (Gate S); the originals are not edited. Every comparison is TP4 against TP4.
# Same helpers as the TP2 runs: m1-runner lib.sh (start_rad, stop_rad, temps), probe.py, checks.py, mixed.py, and
# loop-spec's spec-probe.py (called in place, read-only) and a fixed copy of its spec-metrics.py (sha256 recorded).
#
# Run it plainly after the PM's GPU lane go:   bash tp4-gates.sh
#   PART=all (default) | g1 | gs     run Gate 1, Gate S, or both (both share the one stock spec-off case)
#   EXTRA=1                          also run the informational cases skipped by default (variants, mixed, ngram)
#   ART=<dir>                        output folder (default ../gpu)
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

PART=${PART:-all} EXTRA=${EXTRA:-0}
case $PART in all|g1|gs) ;; *) echo "PART must be all, g1 or gs"; exit 2;; esac
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, start_rad, stop_rad, mem_snap (gpu_idle redefined below)
GS=$RUNNER/gate1/scripts                                   # checks.py (resume, refeed), mixed.py
HERE=$(cd "$(dirname "$0")" && pwd)
LS=$ROOT/plan/hy4-m2-m3/out/loop-spec/scripts             # spec-probe.py (read-only, called in place)
KS=$ROOT/plan/hy4-m2-m3/out/keptn-port/scripts            # verdict-keptn.py (Gate 1 verdict, unchanged)
ART=${ART:-$HERE/../gpu}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_PORT=$K/.home HOME_SPEC=$K/.home-spec HOME_STOCK=$K/.home-stock
Y_OFF=$HERE/tp4-m350-nospec.yaml Y_LOOP=$HERE/tp4-m350-nospec-loop.yaml
Y_SPEC=$HERE/tp4-m350-spec.yaml Y_SPEC_LOOP=$HERE/tp4-m350-spec-loop.yaml Y_NGRAM_LOOP=$HERE/tp4-m350-ngram-loop.yaml
HIP=0,1,2,3 BUSES="03 06 09 20"
echo "tp4-gates (Gate 1 + Gate S, m350) TP4 HIP 0,1,2,3 PART=$PART EXTRA=$EXTRA $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "tp4-gates released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "tp4-gates start $(date) PART=$PART EXTRA=$EXTRA"; temps
git -C $K log --oneline -1; git -C $K status --short | head -20
git -C $K/.worktrees/spec log --oneline -1; git -C $K/.worktrees/spec status --short | head -20
for f in "$BIN" "$HOME_PORT/architectures/hyv4flash.so" "$HOME_SPEC/architectures/hyv4flash.so" \
         "$HOME_STOCK/architectures/hyv4flash.so" "$HOME_PORT/kernels/hy4loop.so" "$HOME_SPEC/kernels/hy4loop.so" \
         "$Y_OFF" "$Y_LOOP" "$Y_SPEC" "$Y_SPEC_LOOP" "$Y_NGRAM_LOOP" "$LS/spec-probe.py" "$HERE/spec-metrics.py" \
         "$KS/verdict-keptn.py" "$HERE/verdict-tp4-spec.py"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
# Every YAML is TP4 and pins num-speculative-tokens (0 where speculation is off).
for f in "$Y_OFF" "$Y_LOOP" "$Y_SPEC" "$Y_SPEC_LOOP" "$Y_NGRAM_LOOP"; do
  grep -qE '^\s*num-speculative-tokens:\s*[0-9]+' "$f" || { echo "$f does not pin num-speculative-tokens"; exit 2; }
  grep -qE '^\s*tp:\s*4\s*$' "$f" || { echo "$f is not tp: 4"; exit 2; }; done
sha256sum $HOME_PORT/architectures/hyv4flash.so $HOME_SPEC/architectures/hyv4flash.so \
          $HOME_STOCK/architectures/hyv4flash.so $LS/spec-probe.py $HERE/spec-metrics.py | tee "$ART/so.sha256"

export PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER RADIANCE_HY4_DFLY RADIANCE_HY4_DFLY_SABOTAGE
CORPUS=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
export RAD_SRC=$CORPUS                                     # spec-probe.py's long prompts read it
[ -d "$CORPUS" ] || { echo "missing corpus $CORPUS"; exit 2; }
# Card map before anything starts: HIP 0,1,2,3 must be buses 03 06 09 20 (torch). HIP 4 is the iGPU: never used.
B4=$(HIP_VISIBLE_DEVICES=$HIP $ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null)
echo "HIP $HIP -> buses: $B4" | tee "$ART/card-map.txt"
[ "$B4" = "$BUSES" ] || { echo "card mapping is not $BUSES; stopping"; exit 2; }

gpu_idle() {  # all four TP4 cards idle: low busy, low VRAM, no other radiance (lib.sh's version checks 03 09 only)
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
SM="python3 -I $HERE/spec-metrics.py"   # fixed copy: the original delta reads the labelled counters as 0
SP="python3 -I $LS/spec-probe.py"

run_case() {  # run_case NAME HOME YAML SPEC(off|dfly2|ngram) "STEPS" ENV...
  local c=$1 home=$2 yaml=$3 spec=$4 steps=$5; shift 5
  local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps)"
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"
  echo "home=$home yaml=$yaml HIP_VISIBLE_DEVICES=$HIP spec=$spec env=$*" > "$out/case.txt"
  if ! start_rad "$BIN" "$yaml" "$out" HIP_VISIBLE_DEVICES=$HIP RADIANCE_HOME="$home" RADIANCE_HY4_ENGRAM_EPS=f32 \
       OMP_NUM_THREADS=4 "$@"; then fail "$c:start"; stop_rad; return; fi
  echo "starts: $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  # The log lists every card; the serving ones say "rank N" (others "not serving"). All four serve, nothing else.
  for b in $BUSES; do grep -qE "card 0000:$b:00.0 +rank [0-9]" "$out/server.log" || { fail "$c:card-$b-not-serving"; stop_rad; return; }; done
  [ "$(grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank' "$out/server.log" | sort -u | wc -l)" = 4 ] || { fail "$c:extra-card-serving"; stop_rad; return; }
  grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank [0-9]+' "$out/server.log" | sort -u > "$out/ranks.txt"
  grep -E "speculation:|DFly2|hyv4flash: .*refus" "$out/server.log" | cut -c1-300 > "$out/spec-line.txt"
  notes "$out"
  case $c in
    t2-zero|t2-zero-spec) grep -qF 'Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor' "$out/loopline.txt" || fail "$c:loopline";;
    t2-*|t3-*|variant-*|mixed-t2*) grep -qF 'Hy4 loop:' "$out/loopline.txt" || fail "$c:loopline";;
    *) grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";;
  esac
  # Each case runs the drafter it claims (Gate S B1; also applied to the spec-off Gate 1 cases).
  case $spec in
    off)   grep -qE "proposes|prompt lookup" "$out/spec-line.txt" && fail "$c:spec-not-off";;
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
    resume) step $c $out resume timeout 600 python3 -I $GS/checks.py resume $out;;
    refeed) step $c $out refeed timeout 1200 python3 -I $GS/checks.py refeed $out;;          # Gate 1's refeed (R3)
    gshort) step $c $out greedy-short timeout 900 $SP greedy $out short;;
    glong)  step $c $out metrics-l0 $SM snap $out long-start
            step $c $out greedy-long timeout 900 $SP greedy $out long
            step $c $out metrics-l1 $SM snap $out long-end
            step $c $out accept-long $SM delta $out long-start long-end;;
    rshort) step $c $out refeed-short timeout 1500 $SP refeed $out short;;
    rlong)  step $c $out refeed-long timeout 1500 $SP refeed $out long;;
    mixed)  step $c $out mixed timeout 600 python3 -B $GS/mixed.py $out;;
    smoke)  for i in 1 2; do step $c $out smoke-$i bash -c "curl -fsS --max-time 60 -H 'Content-Type: application/json' --data '{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three rivers.\"}],\"temperature\":0,\"max_tokens\":16,\"reasoning_effort\":\"none\"}' http://127.0.0.1:$PORT/v1/chat/completions > $out/smoke-$i.json && python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1]))[\"choices\"][0]; assert c[\"message\"][\"content\"] and c[\"finish_reason\"]; print(repr(c[\"message\"][\"content\"]))' $out/smoke-$i.json"; done;;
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
G1=0 GSP=0; [ "$PART" != gs ] && G1=1; [ "$PART" != g1 ] && GSP=1

# Pristine r3.2 plugin, spec off: Gate 1's `stock` (G0 hashes, S2 determinism) and Gate S's `stock-off` (the spec-off
# calibration) are the same server (home-stock + nospec YAML), so they run once; `stock-off` links to it.
ST=""; [ $G1 = 1 ] && ST="parity det tput1"; [ $GSP = 1 ] && ST="${ST:-parity} gshort glong"
run_case stock $HOME_STOCK $Y_OFF off "$ST"
[ $GSP = 1 ] && ln -sfn stock "$ART/stock-off"

if [ $G1 = 1 ]; then  # ---- Gate 1 (home .home, spec off): same cases and steps as gate1-keptn.sh
  # (a) the port with the loop off, no loop variable and PASSES=1.
  run_case off            $HOME_PORT $Y_OFF  off "parity tput1"
  run_case t1             $HOME_PORT $Y_OFF  off "parity"         RADIANCE_LOOP_PASSES=1
  # (b) controls-only T=1 vs T=2 lambda=0 (same kernels line).
  run_case t1-controls    $HOME_PORT $Y_LOOP off "parity tput1 resume refeed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
  run_case t2-zero        $HOME_PORT $Y_LOOP off "parity tput1"   RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
  # Determinism at lambda > 0 and T=3, R3 refeed.
  run_case t2-half        $HOME_PORT $Y_LOOP off "det tput1 resume refeed" $LOOP2H
  run_case t2-one         $HOME_PORT $Y_LOOP off "det"            RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=1
  run_case t3-half        $HOME_PORT $Y_LOOP off "det tput1"      $LOOP3H
  if [ "$EXTRA" = 1 ]; then  # informational at TP2 (smoke text only; mixed.py fails its own null run)
    run_case variant-layer  $HOME_PORT $Y_LOOP off "smoke" $LOOP2H RADIANCE_LOOP_MODE=layer
    run_case variant-reuse  $HOME_PORT $Y_LOOP off "smoke" $LOOP2H RADIANCE_LOOP_ROUTE=reuse
    run_case variant-every  $HOME_PORT $Y_LOOP off "smoke" $LOOP2H RADIANCE_LOOP_ENGRAM=every
    run_case mixed-controls $HOME_PORT $Y_LOOP off "mixed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1 RADIANCE_LOG_STEPS=1
    run_case mixed-t2-half  $HOME_PORT $Y_LOOP off "mixed" $LOOP2H RADIANCE_LOG_STEPS=1
  fi
fi

if [ $GSP = 1 ]; then  # ---- Gate S (home .home-spec; stock .home-stock): same cases and steps as spec-check.sh
  # (A) Identity with DFly2 at depth 5; stock-spec also records the stock spec-on side of (B)'s calibration.
  run_case stock-spec        $HOME_STOCK $Y_SPEC      dfly2 "parity det tput1 gshort glong rlong"
  run_case off-spec          $HOME_SPEC  $Y_SPEC      dfly2 "parity tput1"
  run_case t1-spec           $HOME_SPEC  $Y_SPEC      dfly2 "parity"         RADIANCE_LOOP_PASSES=1
  run_case t1-controls-spec  $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity tput1 rshort rlong" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
  run_case t2-zero-spec      $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity tput1"   RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
  # (B) Calibration on stock: spec off (stock-off, run above) and the rejection storm.
  run_case stock-sabotage    $HOME_STOCK $Y_SPEC      dfly2 "gshort glong rlong" $SAB
  # (B) The loop at lambda 0.5 and T=3: spec off (same home) vs DFly2 vs a rejection storm.
  run_case t2-half-off       $HOME_SPEC  $Y_LOOP      off   "parity gshort glong" $LOOP2H
  run_case t2-half-spec      $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity det tput1 resume gshort glong rshort rlong" $LOOP2H
  run_case t2-half-sabotage  $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity gshort glong rshort rlong" $LOOP2H $SAB
  run_case t3-half-off       $HOME_SPEC  $Y_LOOP      off   "parity gshort glong" $LOOP3H
  run_case t3-half-spec      $HOME_SPEC  $Y_SPEC_LOOP dfly2 "parity det tput1 gshort glong rshort rlong" $LOOP3H
  if [ "$EXTRA" = 1 ]; then  # informational at TP4 (see gpu-check.md): prompt lookup, mixed batch with speculation
    run_case t2-half-ngram       $HOME_SPEC $Y_NGRAM_LOOP ngram "parity tput1 gshort rshort rlong" $LOOP2H RADIANCE_HY4_DFLY=0
    run_case mixed-controls-spec $HOME_SPEC $Y_SPEC_LOOP  dfly2 "mixed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1 RADIANCE_LOG_STEPS=1
    run_case mixed-t2-half-spec  $HOME_SPEC $Y_SPEC_LOOP  dfly2 "mixed" $LOOP2H RADIANCE_LOG_STEPS=1
  fi
fi
# (TP1 case of spec-check.sh: not run here; TP1 is not a TP4 question.)
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
if [ $G1 = 1 ]; then python3 -I $KS/verdict-keptn.py "$ART" | sed 's/^GATE 1:/GATE 1 TP4:/' | tee "$ART/verdict-gate1.txt"; fi
if [ $GSP = 1 ]; then python3 -I $HERE/verdict-tp4-spec.py "$ART" | tee "$ART/verdict-spec.txt"; fi
echo "tp4-gates end $(date)"
