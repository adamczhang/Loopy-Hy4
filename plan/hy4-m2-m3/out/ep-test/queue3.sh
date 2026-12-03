#!/usr/bin/env bash
# PM: after drift40/queue2.sh exits, the expert-layout A/B under the heavy lock.
D=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/ep-test
while pgrep -f "[d]rift40/queue2.sh" >/dev/null; do sleep 20; done
pgrep -af '^[^ ]*/bin/radiance( |$)' && { echo "a radiance server is running; not starting"; exit 2; }
echo "== ep-test $(date +%T)"
flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock bash $D/ep-test.sh > $D/ep-test.log 2>&1
echo "rc=$?"; grep -E "^==|tok/s|clients|whole|width|failed|MemAvail" $D/ep-test.log | cut -c1-170
