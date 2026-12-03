#!/usr/bin/env bash
# hy4-loop/spec: Gate S, the loop under speculation on stock Radiance v2.4.1 + keptn r3.2, m350 TP2 HIP 0+2
# (plus one TP1 case on HIP 0). The keptn-port Gate 1 driver (gate1-keptn.sh) with speculation on: the same
# lib.sh, probe.py, checks.py (resume) and mixed.py, the same card check and temperature pauses; a
# `.home-spec` port home. spec-probe.py adds per-prompt tokens with top-5 logprobs and refeed with margins,
# on 8 short and 2 long (~6-7K-token) prompts.
# Run it plainly, after the PM's GPU lane go:  bash spec-check.sh
# It takes the heavy lock itself (and only then writes the holder note). Already under `flock -x heavy.lock`
# (a parent process), it notices and does not take it again (which would deadlock).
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

ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, gpu_idle, start_rad, stop_rad, mem_snap
GS=$RUNNER/gate1/scripts                                   # checks.py (resume), mixed.py
HERE=$(cd "$(dirname "$0")" && pwd)
KP=$ROOT/plan/hy4-m2-m3/out/keptn-port/scripts             # spec-off YAMLs (Gate 1), num-speculative-tokens: 0
ART=${ART:-$HERE/../gpu}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_SPEC=$K/.home-spec HOME_STOCK=$K/.home-stock
YAML_SPEC=$HERE/tp2-m350-spec.yaml YAML_SPEC_LOOP=$HERE/tp2-m350-spec-loop.yaml
YAML_NGRAM_LOOP=$HERE/tp2-m350-ngram-loop.yaml YAML_TP1_LOOP=$HERE/tp1-m350-spec-loop.yaml
YAML_OFF=$KP/tp2-m350-nospec.yaml YAML_LOOP=$KP/tp2-m350-nospec-loop.yaml
echo "loop-spec Gate S (stock 2.4.1 + r3.2 hy4-loop/spec, m350) TP2 HIP 0+2, TP1 HIP 0 $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "loop-spec released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "spec-check start $(date)"; temps
git -C $K/.worktrees/spec log --oneline -1; git -C $K/.worktrees/spec status --short | head -20
for f in "$BIN" "$HOME_SPEC/architectures/hyv4flash.so" "$HOME_STOCK/architectures/hyv4flash.so" \
         "$HOME_SPEC/kernels/hy4loop.so" "$YAML_SPEC" "$YAML_SPEC_LOOP" "$YAML_NGRAM_LOOP" "$YAML_TP1_LOOP" \
         "$YAML_OFF" "$YAML_LOOP"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
# S1: every YAML pins num-speculative-tokens (0 where speculation is off).
for f in "$YAML_SPEC" "$YAML_SPEC_LOOP" "$YAML_NGRAM_LOOP" "$YAML_TP1_LOOP" "$YAML_OFF" "$YAML_LOOP"; do
  grep -qE '^\s*num-speculative-tokens:\s*[0-9]+' "$f" || { echo "$f does not pin num-speculative-tokens"; exit 2; }; done
sha256sum $HOME_SPEC/architectures/hyv4flash.so $HOME_STOCK/architectures/hyv4flash.so | tee "$ART/so.sha256"

export PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH RADIANCE_LOOP_PASSES \
      RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER RADIANCE_HY4_DFLY RADIANCE_HY4_DFLY_SABOTAGE
CORPUS=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
export RAD_SRC=$CORPUS                                     # spec-probe.py's long prompts read it
[ -d "$CORPUS" ] || { echo "missing corpus $CORPUS"; exit 2; }
# The card map must hold before anything starts: HIP 0,2 = buses 03 09 (TP2); HIP 0 = bus 03 (TP1).
cardmap() { HIP_VISIBLE_DEVICES=$1 $ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null; }
B2=$(cardmap 0,2); B1=$(cardmap 0)
echo "HIP 0,2 -> buses: $B2; HIP 0 -> bus: $B1" | tee "$ART/card-map.txt"
[ "$B2" = "03 09" ] && [ "$B1" = "03" ] || { echo "card mapping is not 03 09 / 03; stopping"; exit 2; }

vram() { for bus in 03 09; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }
step() {  # step CASE OUT NAME CMD...
  local c=$1 out=$2 n=$3; shift 3
  if ! kill -0 "$RADPID" 2>/dev/null; then fail "$c:$n (server gone)"; return 1; fi
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200
}
notes() {  # the plugin's rad_note lines from /graph: the loop line and the DFly2 line
  curl -fsS --max-time 60 "http://127.0.0.1:$PORT/graph" > "$1/graph.json" 2>/dev/null || { echo "no /graph" > "$1/loopline.txt"; return; }
  python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); print("\n".join(x for x in n if "Hy4 loop:" in x))' \
      "$1/graph.json" > "$1/loopline.txt"; gzip -f "$1/graph.json"
}
SM="python3 -I $HERE/spec-metrics.py"
SP="python3 -I $HERE/spec-probe.py"

run_case() {  # run_case NAME HOME YAML "STEPS" ENV...   (HIP=0 / BUSES="03" in the environment for TP1)
  local c=$1 home=$2 yaml=$3 steps=$4; shift 4
  local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps)"
  local hip=${HIP:-0,2} buses=${BUSES:-03 09}
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"
  echo "home=$home yaml=$yaml HIP_VISIBLE_DEVICES=$hip env=$*" > "$out/case.txt"
  if ! start_rad "$BIN" "$yaml" "$out" HIP_VISIBLE_DEVICES=$hip RADIANCE_HOME="$home" RADIANCE_HY4_ENGRAM_EPS=f32 \
       OMP_NUM_THREADS=4 "$@"; then fail "$c:start"; stop_rad; return; fi
  echo "starts: $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  # The log lists every card; the serving ones say "rank N" (others "not serving").
  for b in $buses; do grep -qE "card 0000:$b:00.0 +rank [0-9]" "$out/server.log" || { fail "$c:card-$b-not-serving"; stop_rad; return; }; done
  [ "$(grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank' "$out/server.log" | sort -u | wc -l)" = "$(wc -w <<< "$buses")" ] || { fail "$c:extra-card-serving"; stop_rad; return; }
  grep -E "speculation:|DFly2|hyv4flash: .*refus" "$out/server.log" | cut -c1-300 > "$out/spec-line.txt"
  notes "$out"
  case $c in
    t2-zero*) grep -qF 'Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor' "$out/loopline.txt" || fail "$c:loopline";;
    t2-*|t3-*|tp1-*|mixed-t2*) grep -qF 'Hy4 loop:' "$out/loopline.txt" || fail "$c:loopline";;
    *) grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";;
  esac
  # B1: each case runs the drafter it claims. Spec off: no drafter at all. ngram: prompt lookup alone
  # (RADIANCE_HY4_DFLY=0, since keptn's plugin ignores --spec-ngram's draft_head_off). Else DFly2 at 5.
  case $c in
    *-off)   grep -qE "proposes|prompt lookup" "$out/spec-line.txt" && fail "$c:spec-not-off";;
    *-ngram) grep -qF "prompt lookup only (--spec-ngram 5)" "$out/spec-line.txt" || fail "$c:not-prompt-lookup"
             grep -qF "'dfly2' proposes" "$out/spec-line.txt" && fail "$c:dfly2-served";;
    *)       grep -q "'dfly2' proposes 5" "$out/spec-line.txt" || fail "$c:dfly2-not-served";;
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
    gshort) step $c $out greedy-short timeout 900 $SP greedy $out short;;
    glong)  step $c $out metrics-l0 $SM snap $out long-start
            step $c $out greedy-long timeout 900 $SP greedy $out long
            step $c $out metrics-l1 $SM snap $out long-end
            step $c $out accept-long $SM delta $out long-start long-end;;
    rshort) step $c $out refeed-short timeout 1500 $SP refeed $out short;;
    rlong)  step $c $out refeed-long timeout 1500 $SP refeed $out long;;
    mixed)  step $c $out mixed timeout 600 python3 -B $GS/mixed.py $out;;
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
# (A) Identity with DFly2 at depth 5: pristine plugin, port loop off, controls, T=2 lambda=0.
#     stock-spec also records the stock spec-on side of (B)'s calibration (greedy short/long, refeed long).
run_case stock-spec        $HOME_STOCK $YAML_SPEC      "parity det tput1 gshort glong rlong"
run_case off-spec          $HOME_SPEC  $YAML_SPEC      "parity tput1"
run_case t1-spec           $HOME_SPEC  $YAML_SPEC      "parity"         RADIANCE_LOOP_PASSES=1
run_case t1-controls-spec  $HOME_SPEC  $YAML_SPEC_LOOP "parity tput1 rshort rlong" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
run_case t2-zero-spec      $HOME_SPEC  $YAML_SPEC_LOOP "parity tput1"   RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
# (B) Calibration on stock (pristine plugin, same probes): spec off, and the rejection storm.
run_case stock-off         $HOME_STOCK $YAML_OFF       "parity gshort glong"
run_case stock-sabotage    $HOME_STOCK $YAML_SPEC      "gshort glong rlong" $SAB
# (B) The loop at lambda 0.5: spec off (same-day reference, same home) vs DFly2 vs a rejection storm vs prompt lookup.
run_case t2-half-off       $HOME_SPEC  $YAML_LOOP      "parity gshort glong" $LOOP2H
run_case t2-half-spec      $HOME_SPEC  $YAML_SPEC_LOOP "parity det tput1 resume gshort glong rshort rlong" $LOOP2H
run_case t2-half-sabotage  $HOME_SPEC  $YAML_SPEC_LOOP "parity gshort glong rshort rlong" $LOOP2H $SAB
run_case t2-half-ngram     $HOME_SPEC  $YAML_NGRAM_LOOP "parity tput1 gshort rshort rlong" $LOOP2H RADIANCE_HY4_DFLY=0
run_case t3-half-off       $HOME_SPEC  $YAML_LOOP      "parity gshort glong" $LOOP3H
run_case t3-half-spec      $HOME_SPEC  $YAML_SPEC_LOOP "parity det tput1 gshort glong rshort rlong" $LOOP3H
# (C) Mixed batch with speculation: the controls null run first, then the loop (mixed last).
run_case mixed-controls-spec $HOME_SPEC $YAML_SPEC_LOOP "mixed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1 RADIANCE_LOG_STEPS=1
run_case mixed-t2-half-spec  $HOME_SPEC $YAML_SPEC_LOOP "mixed" $LOOP2H RADIANCE_LOG_STEPS=1
# (D) TP1 on HIP 0 (bus 03), the pilot's shape: last, so a start that does not fit disturbs nothing.
HIP=0 BUSES=03 run_case tp1-t2-half-spec $HOME_SPEC $YAML_TP1_LOOP "tput1 rshort rlong" $LOOP2H
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
python3 -I $HERE/verdict-spec.py "$ART" | tee "$ART/verdict.txt"
echo "spec-check end $(date)"
