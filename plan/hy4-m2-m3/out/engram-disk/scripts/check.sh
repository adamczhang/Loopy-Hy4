#!/usr/bin/env bash
# hy4-loop engram-disk: Engram n-gram tables on disk (ngram-placement disk=DIR on the ext4 Ubuntu drive) and, at TP4,
# host-pool-mib 0, against the ram baselines. Stock Radiance v2.4.1 + keptn r3.2 port (.home), m350.
# Acts on out/hostram/REPORT.md section 4. Cases (run in this order, one lock hold):
#   A  TP4 (HIP 0,1,2,3 = buses 03 06 09 20): a-ram (gate YAML copy) | a-disk-cold (first start, fills DIR) | a-disk-warm
#   B  TP4 loop T=2 lambda=0.5: b-ram | b-disk
#   C  TP2 (HIP 0,2 = buses 03 09): c-ram | c-disk (disk placement only; the pool keeps the experts)
# Steps per case: parity (Gate 1's G0 code000 greedy + g0 traces with logprobs), tput at 1 client and at 16 (TP4) or 8
# (TP2) clients; the disk cases of A and C repeat the many-client run once (rep2: the row cache warm).
# A sampler writes MemAvailable, the server's VmRSS/VmLck and the drive temps every 10 s to mem.tsv.
#
# Run after the PM's GPU lane go:   bash check.sh            (ART=<dir> output, default ../gpu; PART=a|b|c|all)
# It takes the heavy lock itself and writes the holder note; under a parent `flock -x heavy.lock` it does not take it
# again. It refuses to start beside a radiance server it did not start, stops every server it starts, and stops before
# the first start if any NVMe reads 81 C or more (and between cases; start_rad's own pause still applies inside a start).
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

PART=${PART:-all}
case $PART in all|a|b|c) ;; *) echo "PART must be all, a, b or c"; exit 2;; esac
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
RUNNER=$ROOT/plan/hy4-serve-g0/out/m1-runner
S=$RUNNER/scripts; source $S/env.sh; source $S/lib.sh      # temps, maxtemp, start_rad, stop_rad (gpu_idle redefined)
HERE=$(cd "$(dirname "$0")" && pwd)
ART=${ART:-$HERE/../gpu}; mkdir -p "$ART"; : > "$ART/failed"
K=$ROOT/keptn
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance     # stock v2.4.1, unmodified
HOME_PORT=$K/.home
NG=$ROOT/.cache/engram                                     # git-ignored (/.cache/ in the repo .gitignore)
CORPUS=$ROOT/.worktrees/m1/.cache/radsrc-855f2b6b
echo "engram-disk check (n-gram disk + TP4 pool 0, m350) TP4/TP2 PART=$PART $(date -Iseconds)" > $L/heavy.holder
SAMPLER=
trap 'stop_rad; [ -n "$SAMPLER" ] && kill $SAMPLER 2>/dev/null; echo "engram-disk released $(date -Iseconds)" > $L/heavy.holder' EXIT
prog() { echo "$*" > "$ART/progress.txt"; echo "== $* $(date +%T)"; }
fail() { echo "$1" >> "$ART/failed"; echo "FAIL $1"; }
hot() { [ "$(maxtemp)" -ge 81 ]; }

echo "engram-disk start $(date) PART=$PART"; temps | tee "$ART/temps-start.txt"
if hot; then echo "an NVMe drive is at 81 C or more; not starting"; exit 3; fi
git -C $K log --oneline -1; git -C $K status --short | head -20
for f in "$BIN" "$HOME_PORT/architectures/hyv4flash.so" "$HOME_PORT/kernels/hy4loop.so" "$S/probe.py" \
         "$RUNNER/reference/tools/probe.py" "$HERE/verdict.py" "$CORPUS"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
# Each disk YAML differs from its ram copy in the placement line (and at TP4 the pool line) only.
for y in tp4-nospec tp4-nospec-loop tp2-nospec tp2-nospec-loop; do
  d=$(diff <(grep -v '^#' $HERE/$y-ram.yaml) <(grep -v '^#' $HERE/$y-disk.yaml) | grep -E '^[<>]' | sed -E 's/^[<>] +//' | LC_ALL=C sort -u | tr '\n' ';')
  case $y in tp4-*) want="host-pool-mib: 0;host-pool-mib: 26000;ngram-placement: disk=$NG;ngram-placement: ram;";;
             *)     want="ngram-placement: disk=$NG;ngram-placement: ram;";; esac
  [ "$d" = "$want" ] || { echo "$y: disk YAML differs from ram YAML in more than placement/pool: $d"; exit 2; }; done
sha256sum $HOME_PORT/architectures/hyv4flash.so $HOME_PORT/kernels/hy4loop.so $HERE/*.yaml | tee "$ART/so.sha256"
# The table files: ~60.3 GiB once, on the Ubuntu drive (ext4, direct I/O). Cold means no file there yet.
mkdir -p "$NG"; df -h "$NG" | tail -1 | tee "$ART/disk-start.txt"
ls -l "$NG" >> "$ART/disk-start.txt" 2>&1
if ls "$NG"/ngram-*.bin >/dev/null 2>&1; then echo "table files already present: a-disk-cold will not fill (recorded)" | tee -a "$ART/disk-start.txt"
elif [ "$(df -B1G --output=avail "$NG" | tail -1 | tr -d ' ')" -lt 80 ]; then echo "less than 80 GiB free at $NG; stopping"; exit 2; fi

export PORT=18381 MODEL=hy4-flash G0_EFFORT=none MAXTRY=2 RAD_SRC=$CORPUS
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RADIANCE_LOG_STEPS RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
      RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE RADIANCE_LOOP_ENGRAM \
      RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER RADIANCE_HY4_DFLY RADIANCE_HY4_DFLY_SABOTAGE \
      RADIANCE_HY4_ENGRAM_AHEAD
busmap() { HIP_VISIBLE_DEVICES=$1 $ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))' 2>/dev/null; }
# Card map before anything starts. HIP 4 is the iGPU: never used.
for m in "0,1,2,3=03 06 09 20" "0,2=03 09"; do
  b=$(busmap "${m%%=*}"); echo "HIP ${m%%=*} -> buses: $b" | tee -a "$ART/card-map.txt"
  [ "$b" = "${m#*=}" ] || { echo "card mapping for HIP ${m%%=*} is not ${m#*=}; stopping"; exit 2; }; done

# Sampler: every 10 s, the current case, MemAvailable, our server's VmRSS/VmLck (kB) and the max NVMe temperature.
echo -e "time\tcase\tmemavail_kb\tvmrss_kb\tvmlck_kb\tnvme_max_c" > "$ART/mem.tsv"
( while :; do
    c=$(sed -E 's/^case ([^ ]+).*/\1/' "$ART/progress.txt" 2>/dev/null); p=$(pgrep -f "^$BIN --config" | head -1)
    rss=; lck=; [ -n "$p" ] && { rss=$(awk '/^VmRSS:/{print $2}' /proc/$p/status 2>/dev/null); lck=$(awk '/^VmLck:/{print $2}' /proc/$p/status 2>/dev/null); }
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%T)" "${c:-}" "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" "${rss:-}" "${lck:-}" "$(maxtemp)"
    sleep 10; done >> "$ART/mem.tsv" ) &
SAMPLER=$!

gpu_idle() {  # the case's cards idle: low busy, low VRAM, no other radiance
  local ok=0 d
  for d in $BUSES; do P=/sys/bus/pci/devices/0000:$d:00.0
    local b=$(cat $P/gpu_busy_percent) v=$(( $(cat $P/mem_info_vram_used)/1048576 ))
    echo "card $d busy=$b% vram=${v}MiB"; { [ "$b" -le 10 ] && [ "$v" -le 2048 ]; } || ok=1; done
  pgrep -af '^[^ ]*/bin/radiance( |$)' && ok=1
  return $ok
}
step() {  # step CASE OUT NAME CMD...
  local c=$1 out=$2 n=$3; shift 3
  if ! kill -0 "$RADPID" 2>/dev/null; then fail "$c:$n (server gone)"; return 1; fi
  "$@" >> "$out/steps.log" 2>&1 || { fail "$c:$n"; tail -3 "$out/steps.log"; return 1; }
  tail -1 "$out/steps.log" | cut -c1-200
}
loopnote() {
  curl -fsS --max-time 60 "http://127.0.0.1:$PORT/graph" > "$1/graph.json" 2>/dev/null || { echo "no /graph" > "$1/loopline.txt"; return; }
  python3 -I -c 'import json,sys; n=json.load(open(sys.argv[1])).get("notes",[]); print("\n".join(x for x in n if "Hy4 loop:" in x))' \
      "$1/graph.json" > "$1/loopline.txt"; gzip -f "$1/graph.json"
}

run_case() {  # run_case NAME TP YAML MANY "STEPS" ENV...   (TP 4: HIP 0,1,2,3; TP 2: HIP 0,2)
  local c=$1 tp=$2 yaml=$3 many=$4 steps=$5; shift 5
  local out=$ART/$c; mkdir -p "$out"
  if hot; then fail "$c:drive-hot"; temps; echo "an NVMe drive is at 81 C or more; stopping"; exit 3; fi
  if [ "$tp" = 4 ]; then HIP=0,1,2,3 BUSES="03 06 09 20"; else HIP=0,2 BUSES="03 09"; fi
  prog "case $c (tp$tp $steps)"
  local w; for w in $(seq 1 30); do gpu_idle > "$out/idle.txt" 2>&1 && break; sleep 2; done
  gpu_idle >> "$out/idle.txt" 2>&1 || { fail "$c:gpu-not-idle"; cat "$out/idle.txt"; return; }
  echo "home=$HOME_PORT yaml=$yaml HIP_VISIBLE_DEVICES=$HIP env=$*" > "$out/case.txt"
  ls -l "$NG" > "$out/ngram-files-before.txt" 2>&1
  start_rad "$BIN" "$yaml" "$out" HIP_VISIBLE_DEVICES=$HIP RADIANCE_HOME="$HOME_PORT" RADIANCE_HY4_ENGRAM_EPS=f32 \
      OMP_NUM_THREADS=4 "$@" > "$out/start.txt" 2>&1
  local rc=$?; cat "$out/start.txt"
  if [ $rc != 0 ]; then fail "$c:start"; stop_rad; return; fi
  for b in $BUSES; do grep -qE "card 0000:$b:00.0 +rank [0-9]" "$out/server.log" || { fail "$c:card-$b-not-serving"; stop_rad; return; }; done
  [ "$(grep -oE 'card 0000:[0-9a-f]{2}:00.0 +rank' "$out/server.log" | sort -u | wc -l)" = "$tp" ] || { fail "$c:extra-card-serving"; stop_rad; return; }
  # The placement and memory lines the verdict reads (n-gram tier, table files, host pool, pinned total, tiers).
  grep -E 'placement: n-gram table|n-gram table read from|--ngram-placement|--host-pool-mib|host_pool +[0-9.]+ [GM]iB budget|weights by tier|pinned by this process|hy4_host_embed_lookup|direct I/O' \
      "$out/server.log" | cut -c1-300 > "$out/startlines.txt"
  case $c in *-disk*)
    grep -qE 'placement: n-gram table \([0-9.]+ GiB\) disk' "$out/startlines.txt" || fail "$c:ngram-not-disk"
    [ "$(grep -cF "n-gram table read from $NG/ngram-" "$out/startlines.txt")" -ge 1 ] || fail "$c:no-table-file";;
  *) grep -qE 'placement: n-gram table \([0-9.]+ GiB\) ram' "$out/startlines.txt" || fail "$c:ngram-not-ram";; esac
  loopnote "$out"
  case $c in b-*) grep -qF 'Hy4 loop: layers 11-20, 2 passes' "$out/loopline.txt" || fail "$c:loopline";;
             *)   grep -qF 'Hy4 loop:' "$out/loopline.txt" && fail "$c:unexpected-loopline";; esac
  for s in $steps; do case $s in
    parity) step $c $out parity-probe bash -c "cd $RUNNER/reference/tools && RAD_SRC=$CORPUS timeout 900 python3 -B probe.py $PORT $out/code000-probe.json c1,greedy"
            step $c $out parity-g0 timeout 400 python3 -I $S/probe.py g0 $out --reps 1 --logprobs;;
    tput)   step $c $out tput1 timeout 300 python3 -I $S/probe.py tput $out --clients 1
            step $c $out tput$many timeout 600 python3 -I $S/probe.py tput $out --clients $many;;
    rep2)   mkdir -p $out/rep2
            step $c $out tput$many-rep2 timeout 600 python3 -I $S/probe.py tput $out/rep2 --clients $many;;
  esac; done
  kill -0 "$RADPID" 2>/dev/null || fail "$c:server-died"
  grep -cE '^E' "$out/server.log" > "$out/error-lines.txt"
  stop_rad; ls -l "$NG" > "$out/ngram-files-after.txt" 2>&1; temps | tee "$out/temps-end.txt"
}

LOOP2H="RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_DAMP=0.5"
if [ $PART = all ] || [ $PART = a ]; then   # A: TP4 ram baseline vs disk + pool 0, cold then warm
  run_case a-ram       4 $HERE/tp4-nospec-ram.yaml  16 "parity tput"
  run_case a-disk-cold 4 $HERE/tp4-nospec-disk.yaml 16 "parity tput rep2"
  run_case a-disk-warm 4 $HERE/tp4-nospec-disk.yaml 16 "parity tput rep2"
fi
if [ $PART = all ] || [ $PART = b ]; then   # B: TP4 loop T=2 lambda=0.5, ram vs disk + pool 0
  run_case b-ram  4 $HERE/tp4-nospec-loop-ram.yaml  16 "parity" $LOOP2H
  run_case b-disk 4 $HERE/tp4-nospec-loop-disk.yaml 16 "parity" $LOOP2H
fi
if [ $PART = all ] || [ $PART = c ]; then   # C: TP2 ram vs disk (pool kept)
  run_case c-ram  2 $HERE/tp2-nospec-ram.yaml  8 "parity tput"
  run_case c-disk 2 $HERE/tp2-nospec-disk.yaml 8 "parity tput rep2"
fi
prog "done"; df -h "$NG" | tail -1 > "$ART/disk-end.txt"; ls -l "$NG" >> "$ART/disk-end.txt"
echo "failed steps: $(wc -l < $ART/failed)"; cat "$ART/failed"
python3 -I $HERE/verdict.py "$ART" | tee "$ART/verdict.txt"
echo "engram-disk end $(date)"
