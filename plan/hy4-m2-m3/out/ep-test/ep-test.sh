#!/usr/bin/env bash
# PM: expert layout A/B at TP4 (Adam 2026-12-03): keptn's default width-sharded experts vs RADIANCE_HY4_EXPERTS_WHOLE=1
# (whole experts per rank = expert parallelism, even split). Same YAML (collection config, Engram on disk). tput 1/8/16.
set -uo pipefail
ROOT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
S=$ROOT/plan/hy4-serve-g0/out/m1-runner/scripts; source $S/env.sh; source $S/lib.sh
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance; KH=$ROOT/keptn/.home
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
export PORT=18381 MODEL=hy4-flash MAXTRY=1
unset ROCR_VISIBLE_DEVICES RADIANCE_LOG_STEPS; for v in ${!RADIANCE_LOOP_@}; do unset "$v"; done
echo "PM ep-test (m350 T=1 tput, TP4 width vs whole experts) $(date -Iseconds)" > $L/heavy.holder
trap 'stop_rad; echo "PM ep-test released $(date -Iseconds)" > $L/heavy.holder' EXIT
buses() { HIP_VISIBLE_DEVICES=$1 $ROOT/trainer/.venv/bin/python -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))'; }
run() { local name=$1 hip=$2 want=$3 yaml=$4 out=$HERE/$1; shift 4; mkdir -p $out
  export HIP_VISIBLE_DEVICES=$hip; local b; b=$(buses $hip); echo "== $name HIP $hip -> $b $(date +%T)"; temps
  [ "$b" = "$want" ] || { echo "card map mismatch"; return; }
  if ! start_rad "$BIN" "$yaml" "$out" RADIANCE_HOME="$KH" RADIANCE_HY4_ENGRAM_EPS=f32 OMP_NUM_THREADS=4 "$@"; then
     echo "$name: start failed"; grep -hE '^E' $out/server*.log | sort | uniq -c | sort -rn | head -4 | cut -c1-250; stop_rad; return; fi
  grep -m1 -E 'loaded' $out/server.log | cut -c1-200; grep -h -i -E 'whole|width|n_ff_exp|experts .*resident' $out/server.log | sort -u | head -4 | cut -c1-200
  for c in 1 8 16; do timeout 600 python3 -I $S/probe.py tput "$out" --clients $c | tail -1 | python3 -I -c "import json,sys;d=json.loads(sys.stdin.read());print('$name clients',d['clients'],'tok/s',round(d['aggregate_tok_s'],1))"; done
  for bus in 03 06 09 20; do d=/sys/bus/pci/devices/0000:$bus:00.0; echo "  bus $bus VRAM $(( $(cat $d/mem_info_vram_used)/1048576 )) MiB"; done
  awk '/MemAvailable/{print "  MemAvailable", int($2/1048576), "GiB"}' /proc/meminfo
  stop_rad; }
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = nvme ] && t=$(awk '{printf "%.0f",$1/1000}' $h/temp1_input) && [ "$t" -ge 81 ] && { echo "NVMe at ${t}C: stop"; exit 3; }; done
run tp4-width 0,1,2,3 "03 06 09 20" /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-run/tp4-s16-disk.yaml
run tp4-whole 0,1,2,3 "03 06 09 20" /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-run/tp4-s16-disk.yaml RADIANCE_HY4_EXPERTS_WHOLE=1
echo "done $(date +%T)"
