#!/usr/bin/env bash
# PM: after gates-v2/queue.sh (engram-disk) exits: parity-iso GPU check, then drift40 TP4 and TP2. One at a time.
while pgrep -f "[g]ates-v2/queue.sh" >/dev/null; do sleep 20; done
for h in /sys/class/hwmon/hwmon*; do if [ "$(cat $h/name)" = nvme ]; then printf '%s°C ' "$(awk '{printf "%.0f", $1/1000}' $h/temp1_input)"; fi; done; echo
echo "== parity-iso $(date +%T)"; bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/parity-iso/run-gpu.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/parity-iso/run-gpu.log 2>&1; echo "rc=$?"
echo "== drift40 TP4 $(date +%T)"; bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/scripts/drift40.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/drift40-tp4.log 2>&1; echo "rc=$?"
echo "== drift40 TP2 $(date +%T)"; TP=2 bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/scripts/drift40.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/drift40-tp2.log 2>&1; echo "rc=$?"
echo "== done $(date +%T)"
