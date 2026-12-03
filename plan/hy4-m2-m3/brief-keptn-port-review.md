# Brief: keptn-port-review (Opus) — review the loop port onto keptn r3.2 before Gate 1

Read `brief-common.md` in this folder first (its "Engine and state" section is current). Outputs:
`plan/hy4-m2-m3/out/keptn-port-review/REVIEW.md`. Read-only on code: **no edits, no commits, no GPU, no servers.**

## What to review

The uncommitted diff on branch `hy4-loop/port-r3.2` in `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn`
(base tag `exl3-2.4.1-r3.2`, `6e3f284`): `git -C keptn diff` plus the untracked files (`git -C keptn status`). The
porter's own notes are in `plan/hy4-m2-m3/out/keptn-port/` (PORT.md, tests.txt, gpu-check.md, scripts/). Treat their
claims as claims to check, not facts.

References the port must match:
1. Path A (our loop on keptn r3.1): `git -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter diff b279a48 2178b49 -- plugin`.
2. The reviewed fork port: `git -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9 show de153052`,
   its reviews `plan/hy4-serve-g0/out/m1-port-review/REVIEW.md` and `out/m1-port-recheck/RECHECK.md`.
3. What changed in keptn between r3.1 and r3.2: `git -C keptn diff exl3-2.4.1-r3.1 exl3-2.4.1-r3.2 -- plugins/hyv4flash_exl3 common/exl3_arch`.

## Questions to answer, each with file:line evidence

1. **Loop off = stock, bit for bit:** with no `RADIANCE_LOOP_*` set, does any hunk change graph shape, allocation,
   kernel choice, op order or numerics? Is the "fingerprint identical" test actually able to catch a difference?
2. **Semantics:** T passes over core layers (default 11-20 of 42), damping λ (λ=0 still runs the repeats), the
   controls-only switch (`RADIANCE_LOOP_GRAPH=1`, PASSES=1) builds the same graph as T=2 λ=0 minus the repeat, Engram
   anchor (added once at core entry), MoE re-entry on each pass, KV per pass bound correctly (no cross-pass aliasing,
   right positions), coda layers untouched.
3. **Fixes carried from the fork port:** each one present and correct; the two the porter says do not apply
   (shared_up, calibration refusal) — verify both claims against r3.2's code.
4. **Refusals and validation:** speculation and resident KV refused with the loop or controls on; every
   `RADIANCE_LOOP_*` value validated (bad numbers, ERANGE, spaces, out-of-range core) whenever any is set.
5. **Test fixture claims:** r3.2 refuses IQR experts (so the test uses EXL3-V3), and the "dangling pointer in stock
   code's EXL3-V3 declare" with the test fakes — is that a test-only artifact or a real stock bug that could bite the
   real server? Does using bf16 experts for graph hashes leave a gap for EXL3-V3 paths?
6. **TP:** TP2/TP4 correctness of the loop (all-reduce per pass, rank-consistent buffers); loop buffers on GPU only.
7. **Gate 1 script** (`out/keptn-port/gpu-check.md`, `scripts/gate1-keptn.sh`): uses stock Radiance's binary with
   `keptn/.home` vs `keptn/.home-stock`; m350 path; TP2 on HIP 0+2 (buses 03 and 09) and never HIP 4; `exl3i`;
   `RADIANCE_HY4_ENGRAM_EPS=f32`; no speculation; each check compares the right things (a: loop-off vs stock plugin;
   b: controls-T=1 vs T=2 λ=0); stops every server it starts; holds the heavy lock; nothing writes into
   `/run/media/adam-zhang/LAB/Projects/Radiance`.

You may run CPU-only reads, greps, and existing host tests (`ctest --test-dir keptn/build-hy4loop -LE device`) under the
heavy lock (`flock -x .../heavy.lock`, nothing else heavy is running; check drive temps first). No rebuilds into the
porter's build dir; if you need a build, use your own dir inside `keptn/`.

## Deliverable

`REVIEW.md`: findings ranked **blocker / should-fix / nit**, each with file:line, what is wrong, a concrete failure
scenario, and the fix. Then a verdict: "go for Gate 1" or "fix first". Report in the 10-line format.
