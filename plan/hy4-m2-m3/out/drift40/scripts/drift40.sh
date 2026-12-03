#!/usr/bin/env bash
# hy4-loop drift40: Gate S DRIFT on 40 prompts (Adam approved 2026-12-03 ~12:20 PM; the rule is not changed).
# A cut-down copy of gates-v2/scripts/followup.sh (same lock, holder note, foreign-server refusal, card map, ranks,
# temperature pause in lib.sh start_rad, stops every server it starts). Six cases, each one server start, each only
# the short greedy leg (spec-probe.py's gshort with top-5 logprobs) over the 40 prompts of ../prompts.json:
#   stock-off    .home-stock, nospec YAML                      stock spec off   (the drift calibration)
#   stock-spec   .home-stock, spec YAML (DFly2 depth 5)        stock spec on
#   t2-half-off  .home-spec,  nospec-loop YAML, T=2 lambda 0.5 loop spec off
#   t2-half-spec .home-spec,  spec-loop YAML,   T=2 lambda 0.5 loop spec on
#   t3-half-off / t3-half-spec  the same at T=3 lambda 0.5
# The YAMLs and homes are the gates' own (TP4: tp4-gates/scripts; TP2: keptn-port/scripts nospec + loop-spec/scripts
# spec), used in place and never edited. drift-probe.py calls spec-probe.py's request code in place.
#
# Run it plainly after the PM's GPU lane go:   bash drift40.sh
#   TP=4 (default) | 2      TP4: HIP 0,1,2,3 (buses 03 06 09 20); TP2: HIP 0,2 (buses 03 09)
#   ART=<dir>               output folder (default ../gpu-tp$TP)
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

TP=${TP:-4}
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
OUT=$ROOT/plan/hy4-m2-m3/out
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, start_rad, stop_rad, mem_snap (gpu_idle redefined below)
HERE=$(cd "$(dirname "$0")" && pwd)
LS=$OUT/loop-spec/scripts                                  # spec-probe.py (read-only, loaded in place by drift-probe.py)
TG=$OUT/tp4-gates/scripts                                  # fixed spec-metrics.py (read-only, called in place)
KP=$OUT/keptn-port/scripts                                 # TP2 nospec YAMLs (read-only)
case $TP in
  4) HIP=0,1,2,3 BUSES="03 06 09 20" Y_OFF=$TG/tp4-m350-nospec.yaml Y_LOOP=$TG/tp4-m350-nospec-loop.yaml
     Y_SPEC=$TG/tp4-m350-spec.yaml Y_SPEC_LOOP=$TG/tp4-m350-spec-loop.yaml;;
  2) HIP=0,2     BUSES="03 09"       Y_OFF=$KP/tp2-m350-nospec.yaml Y_LOOP=$KP/tp2-m350-nospec-loop.yaml
     Y_SPEC=$LS/tp2-m350-spec.yaml Y_SPEC_LOOP=$LS/tp2-m350-spec-loop.yaml;;
  *) echo "TP must be 4 or 2"; exit 2;;
esac
NB=$(wc -w <<< "$BUSES")
ART=${ART:-$HERE/../gpu-tp$TP}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_SPEC=$K/.home-spec HOME_STOCK=$K/.home-stock
PROMPTS=$HERE/../prompts.json
echo "drift40 (Gate S drift, 40 prompts, m350) TP$TP HIP $HIP $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "drift40 released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "drift40 start $(date) TP=$TP"; temps
git -C $K/.worktrees/spec log --oneline -1; git -C $K/.worktrees/spec status --short | head -20
for f in "$BIN" "$HOME_SPEC/architectures/hyv4flash.so" "$HOME_STOCK/architectures/hyv4flash.so" \
         "$HOME_SPEC/kernels/hy4loop.so" "$Y_OFF" "$Y_LOOP" "$Y_SPEC" "$Y_SPEC_LOOP" "$LS/spec-probe.py" \
         "$TG/spec-metrics.py" "$HERE/drift-probe.py" "$HERE/verdict-drift40.py" "$PROMPTS"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
for f in "$Y_OFF" "$Y_LOOP" "$Y_SPEC" "$Y_SPEC_LOOP"; do
  grep -qE '^\s*num-speculative-tokens:\s*[0-9]+' "$f" || { echo "$f does not pin num-speculative-tokens"; exit 2; }
  grep -qE "^\s*tp:\s*$TP\s*$" "$f" || { echo "$f is not tp: $TP"; exit 2; }; done
python3 -I -c 'import json,sys; assert len(json.load(open(sys.argv[1]))) == 40' "$PROMPTS" || { echo "prompts.json is not 40 prompts"; exit 2; }
sha256sum $HOME_SPEC/architectures/hyv4flash.so $HOME_STOCK/architectures/hyv4flash.so $HOME_SPEC/kernels/hy4loop.so \
          $LS/spec-probe.py $TG/spec-metrics.py $HERE/drift-probe.py "$PROMPTS" | tee "$ART/so.sha256"

export PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER RADIANCE_HY4_DFLY RADIANCE_HY4_DFLY_SABOTAGE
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

run_case() {  # run_case NAME HOME YAML SPEC(off|dfly2) ENV...
  local c=$1 home=$2 yaml=$3 spec=$4; shift 4
  local out=$ART/$c; mkdir -p "$out"; prog "case $c (gshort x40)"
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
    t2-*) grep -qF 'Hy4 loop: layers 11-20, 2 passes, block, damping 0.5,' "$out/loopline.txt" || fail "$c:loopline";;
    t3-*) grep -qF 'Hy4 loop: layers 11-20, 3 passes, block, damping 0.5,' "$out/loopline.txt" || fail "$c:loopline";;
    *) grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";;
  esac
  case $spec in
    off)   grep -qE "proposes|prompt lookup" "$out/spec-line.txt" && fail "$c:spec-not-off";;
    dfly2) grep -q "'dfly2' proposes 5" "$out/spec-line.txt" || fail "$c:dfly2-not-served";;
  esac
  snap loaded "$out"
  step $c $out metrics-0 $SM snap $out start
  step $c $out greedy-short timeout 1200 python3 -I $HERE/drift-probe.py $out
  step $c $out metrics-end $SM snap $out end
  step $c $out accept-all $SM delta $out start end
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  snap end "$out"; grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  stop_rad; temps
}

LOOP2H="RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5"
LOOP3H="RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5"
run_case stock-off     $HOME_STOCK $Y_OFF       off
run_case stock-spec    $HOME_STOCK $Y_SPEC      dfly2
run_case t2-half-off   $HOME_SPEC  $Y_LOOP      off   $LOOP2H
run_case t2-half-spec  $HOME_SPEC  $Y_SPEC_LOOP dfly2 $LOOP2H
run_case t3-half-off   $HOME_SPEC  $Y_LOOP      off   $LOOP3H
run_case t3-half-spec  $HOME_SPEC  $Y_SPEC_LOOP dfly2 $LOOP3H
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
python3 -I $HERE/verdict-drift40.py --tp $TP "$ART" | tee "$ART/verdict-drift40.txt"
echo "drift40 end $(date)"
