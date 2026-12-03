# Brief: keptn-porter (Opus) — move the loop to stock Radiance + keptn's plugin (r3.2)

Read `brief-common.md` in this folder first (its engine section describes the OLD engine, Code000's fork; this task
replaces it). Outputs: `plan/hy4-m2-m3/out/keptn-port/`. No commits, no pushes.

## Decision (owner, 2026-12-03)

"Move to stock Radiance … move to keptn's repo." The serving engine becomes **unmodified stock Radiance v2.4.1**
(StillDeadcode, Plugin ABI 46) plus **keptn's out-of-tree plugin repo** `codeberg.org/keptn42/radiance-exl3-oot`
at release tag **`exl3-2.4.1-r3.2`** (commit `6e3f284`), which is what keptn and Hero422 maintain for the EXL3-V3
m-series. Base model: m350 (`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad`).
Code000's fork (`engine/`) is no longer the target; keep it only as a read-only reference.

## Where to work

- keptn's repo is cloned at `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn` (git-excluded from our repo),
  checked out at `exl3-2.4.1-r3.2`. Create branch `hy4-loop/port-r3.2` there and make all edits on it. Never push.
- Stock Radiance v2.4.1: source and build at `/run/media/adam-zhang/LAB/Projects/Radiance` (tag `v2.4.1`; binary
  `build/bin/radiance`). Read-only: do not write there. Build the plugin out-of-tree against it the way keptn's
  README / `install.sh` / `Dockerfile.build` describe, into a build dir inside `keptn/` and our own Radiance home
  `keptn/.home` (git-ignored there or excluded). ROCm as keptn's docs say for gfx1201 (the fork used core-10.1; check
  what r3.2 expects).

## What to port (two references)

1. **Path A** — our loop on keptn's r3.1: `git -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter diff b279a48
   2178b49 -- plugin` (loop header, `hyv4flash.cpp` hooks, Engram anchor, MoE re-entry, `kernels/hy4loop` lerp,
   tests). Written for this plugin, but for r3.1; r3.2 changed `hyv4flash_moe.h`, `_engram.h`, `_dfly.h`, `_common.h`
   and removed `_calib.h` (`git diff exl3-2.4.1-r3.1 exl3-2.4.1-r3.2 -- plugins/hyv4flash_exl3 common/exl3_arch`).
2. **The reviewed fork port** — `git -C engine/.worktrees/c9e9 show de153052` with its reviews
   `plan/hy4-serve-g0/out/m1-port-review/REVIEW.md` and `out/m1-port-recheck/RECHECK.md`. Carry over every fix it
   has that path A lacks: λ=0 runs the repeats (`enabled()` = passes > 1); the controls-only switch
   `RADIANCE_LOOP_GRAPH=1` with PASSES=1; refuse speculation / resident KV when the loop or controls are on; validate
   every `RADIANCE_LOOP_*` value whenever any is set (ERANGE, spaces); the reuse + shared-expert `shared_up` fix where
   it applies; a `// hy4-loop` marker on every hunk; the same env variable names and `/graph` loop note.

## Behaviour that must hold

Loop off = stock plugin, bit for bit (no extra allocations or kernels). Controls-T=1 vs T=2 λ=0 bit-identical. Core
layers a config value (default 11-20 of 42, `engram_rule: anchor`). Loop buffers on the GPU only (host RAM is tight).
The synthetic adapter parse test keeps working. Serve with `RADIANCE_HY4_ENGRAM_EPS=f32`.

## Build and tests (you hold the heavy lane; nothing else is running)

Heavy lock: `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`.
Nothing else heavy runs now, so `-j32`. Check drive temps first. Run keptn's own tests plus the ported ones (CPU only;
**no GPU runs, no servers** — the PM schedules Gate 1 on HIP 0+2 after an Opus review).

## Deliverables

The uncommitted diff on `hy4-loop/port-r3.2`, building cleanly; `out/keptn-port/PORT.md` (hunk map: each change →
file/function/line, with its path-A and fork-port origin), `port.diff`, `tests.txt`, and `gpu-check.md` (exact stock
Radiance + plugin home + YAML for m350 at TP2 on HIP 0+2 with `exl3i`, the G0 hash run, Gate 1 (a) loop-off vs stock
plugin, (b) controls-T=1 vs T=2 λ=0, determinism at λ>0 and T=3, R3 refeed, mixed batch with a controls null run,
1-client tok/s). Report in the 10-line format. If a hook point has no clean equivalent in r3.2, stop and report
(`blocked`) rather than restructure.
