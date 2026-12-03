# Brief: loop-spec (Opus) — speculative decoding with the loop on (owner requirement before any cloud work)

Read `brief-common.md` and `brief-resume-common.md` first (ignore their "PM is running M2" line; the GPU lane is
the PM's; you are desk-only). Outputs: `plan/hy4-m2-m3/out/loop-spec/`.

## Why
Owner, 2026-12-03: "speculative decoding is required before we do cloud work." Our loop port (keptn repo, branch
`hy4-loop/port-r3.2`, commit `8452620`) **refuses** speculation when the loop or controls are on (`hyv4flash.cpp`
`declare`, ~1103-1106, and ~1359 "no DFly2 drafter when graph_on()"; PORT.md rows F-S1). The refusal was a guard:
see `plan/hy4-serve-g0/out/m1-port-review/REVIEW.md` S1 — (1) the DFly2 drafter pass is not wired into the loop
graph, (2) a model-free drafter (suffix/ngram) would run verify steps whose rollback of the loop's virtual-layer
state (per-pass KV bindings, indexer tail state) was never tested. keptn's tuned m350 config uses
`num-speculative-tokens: 5` (`/run/media/adam-zhang/LAB/Projects/radiance-exl3-oot/runs/m350-tune/base.yaml`) and
reported ~107 tok/s; without speculation we measure 69.4 tok/s (T=1), 54.7 (T=2), 47.2 (T=3).

## Task
1. **Understand** how speculation works for Hy4 on stock 2.4.1 + keptn r3.2: which drafters exist (DFly2, suffix,
   ngram, MTP?), what the drafter reads from the target (hidden states, which layer), the verify graph (multi-row
   decode), and how rejected tokens are rolled back (KV, indexer/DSA state, Engram, any per-layer tail state).
2. **Design** the loop under speculation: verify rows through T passes of 11-20 with correct per-pass KV writes and
   rollback; what the drafter consumes when the loop is on (final looped hidden state vs T=1); whether controls-T=1
   with speculation must equal stock speculation bit for bit (it should) and greedy spec-on = spec-off at T=2/T=3.
   Note the expected acceptance-rate effect of a looped (and later trained) target on a drafter trained on T=1.
3. **Implement** on a new branch `hy4-loop/spec` off `8452620` in a separate git worktree of the keptn repo (e.g.
   `keptn/.worktrees/spec`, excluded), every hunk `// hy4-loop` marked, loop-off unchanged bit for bit. Lift the
   refusal only for the paths you implement and test; keep refusing the rest (and keep refusing i8 KV with the loop).
   If a hook point has no clean equivalent or it needs edits to stock Radiance, **stop and report** the design first.
4. CPU tests: graph/schedule tests for verify rows with the loop (TP1/2/4), rollback tests, loop-off fingerprint
   unchanged. Build under the heavy lock (it waits while the PM's GPU jobs run), `-j32` when you hold it, your own
   build dir and plugin home (`keptn/.home-spec`).
5. `gpu-check.md` + script for the PM: greedy spec-on vs spec-off identical at T=1 (stock and port), controls-T=1,
   T=2 λ=0 and λ=0.5, T=3; acceptance rate and 1-client tok/s per setup; mixed batch; HIP 0+2 card check 03/09.

No GPU, no servers, no commits, never push. Report in the 10-line format; `out/loop-spec/DESIGN.md` and `PORT.md`.
