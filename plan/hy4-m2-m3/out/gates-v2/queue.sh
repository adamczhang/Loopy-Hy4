#!/usr/bin/env bash
# PM: after tp4-gates.sh exits, run the Gate S v2 follow-ups (TP4, then TP2) and the engram-disk check, one at a time.
while pgrep -f "tp4-gates/scripts/tp4-gates.sh" >/dev/null; do sleep 20; done
echo "== followup TP4 $(date +%T)"; bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/scripts/followup.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/followup-tp4.log 2>&1; echo "rc=$?"
echo "== followup TP2 $(date +%T)"; TP=2 bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/scripts/followup.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/followup-tp2.log 2>&1; echo "rc=$?"
echo "== engram-disk $(date +%T)"; bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/engram-disk/scripts/check.sh > /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/engram-disk/gpu.log 2>&1; echo "rc=$?"
echo "== done $(date +%T)"
