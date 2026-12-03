# Brief: m4-prep resume (Opus) — finish round 2 and point M4 at stock Radiance + keptn r3.2

Read `brief-common.md`, `brief-resume-common.md`, then your original `brief-m4prep.md`, the review
`out/m4-prep-review/REVIEW.md`, and `out/m4-prep/` (REPORT.md, RUNBOOK.md, radiance-m350.yaml, manifests). Worktree:
`/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea` (branch `t3/m4-prep-implementation`).
Round 2 was interrupted while rebuilding the frozen sets with stricter gold filters; the scorer and eval-cap fixes
were done. Check the worktree diff and outputs to see exactly what is finished; do not redo finished work.

## Task (desk only)
1. Finish the round-2 review fixes: B1 pool order (salted hash, any prefix keeps the mix), B2 format-blind scorer, bad
   golds dropped, code boilerplate rules, staged held-out (158-item calibration probe → fixed half ~2,800 for M8 →
   full set once for M10), eval cap independent of the training row length. Rebuild the frozen sets once, record
   hashes (SHA256SUMS, manifests), keep decontamination against the pool, M2's probes and BetterBench.
2. Point everything at the new engine: `radiance-m350.yaml` from `out/keptn-port/scripts/tp2-m350-nospec.yaml` (port,
   bf16 KV, `exl3i`, no speculation); RUNBOOK uses the stock binary + `keptn/.home` + core-10.2 env + card check;
   the teacher id becomes `radiance-2.4.1+keptn-r3.2-8452620/m350/<sha>/tp2/t1/f32/exl3i`.
3. RUNBOOK sections the PM will run on GPU: (a) probe calibration on m350 at T=1 (158 items; if the baseline is above
   75%, the exact family swap to make and re-freeze); (b) collection to ~2,600 kept rows on TP2 HIP 0+2 with the
   drop-rate stop rule by source and difficulty, measured tok/s replacing estimates; (c) Gate 2 summary script
   (counts, drop rates, samples).
4. CPU tests pass.

Deliver: the updated worktree (uncommitted), refreshed `out/m4-prep/` (REPORT.md, RUNBOOK.md, manifests), and the
10-line report.
