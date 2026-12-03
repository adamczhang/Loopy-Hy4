# Brief: drop-l3 (Opus) — make held-out set v3 without math Level 3, recompute the calibration

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/m4-prep-v3/` (the new frozen sets) and
`plan/hy4-m2-m3/out/drop-l3/REPORT.md`. **No GPU, no servers, no commits.** CPU work under the heavy lock
(`flock -x .../heavy.lock`) once Gate S releases it if it is heavy; light reads and small scripts need no lock.

## Why (owner decision, 2026-12-03 11:50 AM)

The v2 probe calibration (`out/m4-run/v2/calibration.json`) reads 78.2% reweighted, above the 75% ceiling. Math
Level 3 is 16/16 with held-out weight 0.1591: questions the base always gets right can only regress, so they dilute
a paired +2-point gain. Adam approved dropping **math Level 3 from every held-out set**. Projected reweighted score:
(0.7824 − 0.1591) / (1 − 0.1591) ≈ 74.1%. Nothing else changes: no family swaps, no Level 5 top-up.

## Task

1. Code: the M4 data tools in `/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea`
   (`loop_data/`: `refreeze.py`, calibrate, the set loaders and their manifest/hash checks; venv `.venv/bin/python`).
   Work out how strata, weights, manifests and `SHA256SUMS` fit together before writing anything.
2. Build `out/m4-prep-v3/` from `out/m4-prep-v2/` (read-only; never modify v2): remove math Level 3 rows from
   `heldout.jsonl`, `m8-half-a.jsonl` and `probe.jsonl`; regenerate `evaluation-manifest.json` counts/weights/hashes and
   `SHA256SUMS` the way the tools expect. `pilot-pool.jsonl` and its manifest stay byte-identical unless a loader
   requires otherwise (removed held-out rows must NOT move into the pool; say if a check needs them anywhere). Keep the
   other files (exclusions, drops, yaml, tokenizer hash) as they are or regenerate them consistently.
   Prefer a small script (keep it in `out/drop-l3/`) or an existing tool option over hand edits; if a tool change is
   needed, make it in the worktree and list it (no commit).
3. Verify: `sha256sum -c` passes; every loader/validator the collection and evaluation paths use accepts v3
   (`out/m4-prep/scripts/m4-gpu-tp.sh` reads `SETS`); held-out/pool disjointness still holds; row counts per stratum
   before/after.
4. Recompute calibration **offline** for v3 from the existing v2 probe results (`out/m4-run/v2/probe-base-c1.graded.jsonl`
   and friends): same items, same server, greedy, so no GPU re-measure is needed if the calibrate code can score from
   graded rows. Write `out/m4-run/v3/calibration.json` in the same format. If offline scoring is impossible, say so and
   give the exact GPU command instead (the PM runs GPU).

Report in the 10-line format: v3 counts (probe / half / full before → after), reweighted score, decision field,
verification results, any tool change.
