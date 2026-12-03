# Brief: m1-porter (Codex) — port the loop (path A) onto Code000's engine fork at c9e93c74

First read `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/brief-common.md` (project, design
choices, machine, rules, report format). Your name for outputs: `m1-porter` (write to `plan/hy4-serve-g0/out/m1-porter/`).

## Why

keptn's out-of-tree plugin r3.1 on stock Radiance 2.4.1 cannot serve u3. The owner chose to build the loop inside
Code000's engine fork (`RadianceHy4Flash`, v2.2.0, ABI 46). Our private clone is
`/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/` (git-excluded from our repo). Commit `c9e93c74` builds
here with ROCm 10.1 and serves u3 at TP2 with greedy hashes identical to `855f2b6b`
(`plan/hy4-serve-g0/out/m1-runner/engine/README.md`). That is the port target.

## Where to work

- Checkout: `engine/.worktrees/c9e9` (detached work branch `hy4-loop/base-c9e93c74`). First run
  `git switch -c hy4-loop/port-c9e93c74` there. Make all edits on that branch. **Do not commit**; the PM reviews and
  commits. Never touch Code000's own checkout at `/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash`, and never push.
- The model code: `engine/.worktrees/c9e9/arch/hyv4flash/` (`hyv4flash.cpp`, `_engram.h`, `_moe.h`, `_common.h`, ...).
  Kernel library: renamed to `libr4d_hy4flash` at this commit; find its CMake target and kernel source layout.

## What to port (source: our repo, `plugin/`, diff `b279a48..2178b49`)

`git -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter diff b279a48 2178b49 -- plugin` shows every edit we made
to keptn r3.1 (15 files, +1,183/-28):

- `plugins/hyv4flash_exl3/hyv4flash_loop.h` (new: loop config, schedule, state), the `hyv4flash.cpp` edits
  (+132: core entry/exit, repeat scheduling, λ lerp, T), `hyv4flash_engram.h` (+34: `engram_rule: anchor`, the
  layer-11 Engram added once at core entry), `hyv4flash_moe.h` (+17) and `common/exl3_arch/rad_block_moe_q_exl3.h`
  (+29) (re-entrant MoE across passes).
- `kernels/hy4loop/loop_lerp.{cpp,h,hip}` (new kernel).
- Tests: `tests/loop_graph_test.cpp`, `loop_lerp_test.cpp`, `loop_schedule_cases.inc`, `test_loop_math.py`.
- `path-a/CMakeLists.txt`, `tools/make_loop_home.sh`: replace with the fork's own build wiring (add the kernel and
  tests to the fork's CMake; no separate plugin build).

The fork's `hyv4flash` is a different, newer code base (its own Engram, indexer, attention, MoE; 10 commits of speed
work since 855f2b6b). Port the **behaviour**, not the text: find the fork's equivalent of each hook point, and keep the
edits small and grouped (`// hy4-loop:` markers) so they can be re-applied after a rebase.

## Behaviour that must hold

1. Loop off (default, or T=1): the code path is identical to stock c9e93c74; no extra allocations, no changed kernels.
   Its greedy outputs must stay bit-identical to the recorded hashes.
2. T>=2 with λ=0 (the second pass changes nothing) must be **bit-identical** to T=1. That is the Gate 1 test.
3. Core layers are config values (default 11-20 of 42, 0-based), plus `engram_rule: anchor`, T, and λ. Use the same
   config keys path A used, read from the model YAML or environment the way the fork reads its other options.
4. Memory: host RAM is tight (the server peaks at 107.5 GiB of 121 GiB). Keep loop buffers on the GPU; no host-side
   copies of activations or weights.
5. The synthetic adapter parse test (contract `plan/archive/hy4-loop-build/out/inputs/plugin.md` section (c);
   sample `plan/hy4-serve-g0/out/m1-runner/adapter-synthetic.json`; files in `.worktrees/m1/.cache/adapters/`) keeps
   working if path A had it. If not, add a small parse-only test.

## Build and tests (you hold the CPU-heavy slot; no GPU)

- Build recipe as the runner used (`plan/hy4-serve-g0/out/m1-runner/engine/README.md` and `scripts/`): ROCm
  `/opt/rocm/core-10.1`, the build dir inside the c9e9 worktree, `flock -x <heavy.lock> ninja -j32`. Before each
  build, check that nothing else heavy runs (`pgrep -fa 'ninja|ctest|bin/radiance'`). If something does, use -j16.
  Check drive temperatures first.
- Run the CPU and unit tests you ported, plus the fork's own CPU tests (ctest -j16 under the lock). Known card-test
  failures from Code000: `mem_test_card`, `place_test_card`, `table_fill_test_card`; ignore those three.
- **No GPU runs, no servers.** The m1-runner does the GPU exactness check after the PM's review.

## Deliverables

- The uncommitted diff on `hy4-loop/port-c9e93c74`, building cleanly.
- `out/m1-porter/PORT.md`: a table mapping each path-A edit to its fork location (file, function, line) and noting what
  changed in the port and why. This becomes the durability list for re-porting after a rebase.
- `out/m1-porter/port.diff` (`git diff` of your branch) and `out/m1-porter/tests.txt` (test results, short).
- `out/m1-porter/gpu-check.md`: the exact commands and YAML changes the runner should use for (a) T=1 hash
  reproduction, (b) T=2 λ=0 exactness, (c) T=2 λ>0 runs (untrained, just must not crash), and (d) synthetic adapter parse.

Report in the common format. If a hook point has no clean equivalent in the fork, stop and report (`blocked`) instead
of making a large restructure.
