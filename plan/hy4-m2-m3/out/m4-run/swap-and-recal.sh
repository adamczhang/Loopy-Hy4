#!/usr/bin/env bash
# PM: RUNBOOK (a) swap path — refreeze on CPU under the lock, verify, then re-measure the v2 probe once on GPU.
set -uo pipefail
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
M4=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-prep
RUN=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-run
WT=/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea
cd "$WT"; PY=.venv/bin/python
CMD=$(cat $RUN/refreeze-cmd.txt)
echo "== refreeze $(date +%T)"; flock -x $LOCK bash -c "PY=$PY; $CMD" || { echo "refreeze failed"; exit 1; }
(cd $M4/../m4-prep-v2 && sha256sum --quiet -c SHA256SUMS) || { echo "v2 SHA256SUMS fail"; exit 1; }
echo "== v2 calibrate $(date +%T)"
mkdir -p $RUN/v2
RUN=$RUN/v2 SETS=$M4/../m4-prep-v2 flock -x $LOCK bash $M4/scripts/m4-gpu.sh calibrate
echo "exit $?"
