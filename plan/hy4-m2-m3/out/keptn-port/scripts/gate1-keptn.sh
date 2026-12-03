#!/usr/bin/env bash
# hy4-loop: G0 + Gate 1 on stock Radiance v2.4.1 + keptn r3.2 (port vs pristine), m350 TP2 HIP 0+2.
# Adapted from plan/hy4-serve-g0/out/m1-runner/gate1/scripts/gate1.sh (same steps, recheck fixes R1-R3, R5,
# one start retry); the loop line is read from /graph notes, not the server log (m1 Gate 1 finding).
# Run the whole script under: flock -x <heavy.lock> bash gate1-keptn.sh  (PM's GPU lane go first).
set -uo pipefail
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, gpu_idle, start_rad, stop_rad, mem_snap
GS=$RUNNER/gate1/scripts                                   # checks.py (resume, refeed), mixed.py
HERE=$(cd "$(dirname "$0")" && pwd)
ART=${ART:-$HERE/../gate1}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_PORT=$K/.home HOME_STOCK=$K/.home-stock
YAML=$HERE/tp2-m350-nospec.yaml YAML_LOOP=$HERE/tp2-m350-nospec-loop.yaml
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
echo "keptn-port Gate 1 (stock 2.4.1 + r3.2 port, m350) TP2 HIP 0+2 $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "keptn-port released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }

echo "gate1 start $(date)"; temps
git -C $K log --oneline -1; git -C $K status --short | head -20
for f in "$BIN" "$HOME_PORT/architectures/hyv4flash.so" "$HOME_STOCK/architectures/hyv4flash.so" \
         "$HOME_PORT/kernels/hy4loop.so" "$YAML" "$YAML_LOOP"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
sha256sum $HOME_PORT/architectures/hyv4flash.so $HOME_STOCK/architectures/hyv4flash.so | tee "$ART/so.sha256"

export HIP_VISIBLE_DEVICES=0,2 PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2
unset ROCR_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH RADIANCE_LOOP_PASSES \
      RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER
CORPUS=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
# S1 (review): HIP 0,2 must be buses 03 and 09 (the x8 cards) before anything starts.
BUSES=$($ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null)
echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES -> buses: $BUSES" | tee "$ART/card-map.txt"
[ "$BUSES" = "03 09" ] || { echo "card mapping is not 03 09; stopping"; exit 2; }

vram() { for bus in 03 09; do d=/sys/bus/pci/devices/0000:$bus:00.0
  echo "bus $bus VRAM used $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB of $(( $(cat $d/mem_info_vram_total)/1048576 ))"; done; }
snap() { { echo "-- $1 $(date +%T)"; mem_snap; vram; } >> "$2/memory.txt"; }
step() {  # step CASE OUT NAME CMD...
  local c=$1 out=$2 n=$3; shift 3
  if ! kill -0 "$RADPID" 2>/dev/null; then fail "$c:$n (server gone)"; return 1; fi
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200
}
loopnote() {  # the plugin's rad_note lines from /graph
  curl -fsS --max-time 60 "http://127.0.0.1:$PORT/graph" > "$1/graph.json" 2>/dev/null || { echo "no /graph" > "$1/loopline.txt"; return; }
  python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); print("\n".join(x for x in n if "Hy4 loop:" in x))' \
      "$1/graph.json" > "$1/loopline.txt"; gzip -f "$1/graph.json"
}

run_case() {  # run_case NAME HOME YAML "STEPS" ENV...
  local c=$1 home=$2 yaml=$3 steps=$4; shift 4
  local out=$ART/$c; mkdir -p "$out"; prog "case $c ($steps)"
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  snap before "$out"
  echo "home=$home yaml=$yaml env=$*" > "$out/case.txt"
  if ! start_rad "$BIN" "$yaml" "$out" RADIANCE_HOME="$home" RADIANCE_HY4_ENGRAM_EPS=f32 \
       OMP_NUM_THREADS=4 "$@"; then fail "$c:start"; stop_rad; return; fi
  echo "starts: $(ls $out/server.try*.log | wc -l)" >> "$out/steps.log"
  for b in 03 09; do grep -qF "0000:$b:00.0" "$out/server.log" || { fail "$c:card-$b-missing"; stop_rad; return; }; done
  loopnote "$out"
  case $c in
    t2-zero) grep -qF 'Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor' "$out/loopline.txt" || fail "$c:loopline";;
    t2-*|t3-*|variant-*|mixed-t2*) grep -qF 'Hy4 loop:' "$out/loopline.txt" || fail "$c:loopline";;
    *) grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";;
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

# G0: the pristine r3.2 plugin on stock Radiance (the hashes every other case is held to).
run_case stock          $HOME_STOCK $YAML      "parity det tput1"   # S2: stock determinism, so a gate (a) miss can be attributed
# Gate 1 (a): the port with the loop off, no loop variable and PASSES=1.
run_case off            $HOME_PORT  $YAML      "parity tput1"
run_case t1             $HOME_PORT  $YAML      "parity"         RADIANCE_LOOP_PASSES=1
# Gate 1 (b): controls-only T=1 vs T=2 lambda=0 (same kernels line).
run_case t1-controls    $HOME_PORT  $YAML_LOOP "parity tput1 resume refeed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1
run_case t2-zero        $HOME_PORT  $YAML_LOOP "parity tput1"   RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0
# Determinism at lambda > 0 and T=3, R3 refeed.
run_case t2-half        $HOME_PORT  $YAML_LOOP "det tput1 resume refeed" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5
run_case t2-one         $HOME_PORT  $YAML_LOOP "det"            RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=1
run_case t3-half        $HOME_PORT  $YAML_LOOP "det tput1"      RADIANCE_LOOP_PASSES=3 RADIANCE_LOOP_DAMP=0.5
run_case variant-layer  $HOME_PORT  $YAML_LOOP "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_MODE=layer
run_case variant-reuse  $HOME_PORT  $YAML_LOOP "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ROUTE=reuse
run_case variant-every  $HOME_PORT  $YAML_LOOP "smoke" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOOP_ENGRAM=every
# Mixed batch: the controls null run first, then the loop (mixed last, R1).
run_case mixed-controls $HOME_PORT  $YAML_LOOP "mixed" RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_GRAPH=1 RADIANCE_LOG_STEPS=1
run_case mixed-t2-half  $HOME_PORT  $YAML_LOOP "mixed" RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5 RADIANCE_LOG_STEPS=1
prog "done"; echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
python3 -I $HERE/verdict-keptn.py "$ART" | tee "$ART/verdict.txt"
echo "gate1 end $(date)"
