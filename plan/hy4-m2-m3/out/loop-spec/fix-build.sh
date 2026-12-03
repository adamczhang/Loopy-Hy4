#!/usr/bin/env bash
# loop-spec-fix: rebuild the spec plugin + tests and run the CPU suite (run under the heavy lock).
set -uo pipefail
echo "loop-spec-fix CPU build+ctest (keptn/.worktrees/spec) $(date -Iseconds)" > /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.holder
echo "lock acquired $(date -Iseconds)"
PATH=/opt/rocm/core-10.2/bin:$PATH ninja -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.worktrees/spec/build-spec -j32 hyv4flash hyv4flash_test hy4loop hy4_loop_lerp_test \
  hy4_loop_graph_test hy4_loop_graph_stock hy4_loop_spec_test hy4_loop_spec_stock 2>&1 | tail -25
ctest --test-dir /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.worktrees/spec/build-spec -j8 -R 'hy4_loop|hyv4flash_test' -LE device 2>&1 | tail -14
/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.worktrees/spec/build-spec/plugins/hyv4flash_exl3/hy4_loop_spec_test 2>&1 | tail -5 || true
echo "loop-spec-fix released $(date -Iseconds)" > /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.holder
