# Brief: loop-spec-review (Opus) — review speculative decoding with the loop before Gate S

Read `brief-common.md` and `brief-resume-common.md` (ignore the "PM is running M2" line). Read-only on code: no edits,
no commits, no GPU, no servers. Output: `plan/hy4-m2-m3/out/loop-spec-review/REVIEW.md`.

## What to review
The uncommitted diff in `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.worktrees/spec` (branch
`hy4-loop/spec` off `8452620`): `git -C <that worktree> diff` plus untracked files. The author's notes:
`plan/hy4-m2-m3/out/loop-spec/` (DESIGN.md, PORT.md, tests.txt, gpu-check.md, scripts/). Treat every claim as a claim
to check. Background on why speculation was refused: `plan/hy4-serve-g0/out/m1-port-review/REVIEW.md` S1 and
`plan/hy4-m2-m3/out/keptn-port/PORT.md`.

## Questions (each with file:line evidence)
1. **Drafter input:** does DFly2 really read only the final hidden state and layers 25/29/33/37/41 (outside core 11-20)
   in r3.2? What does it read at T=2/T=3 — the post-loop states (correct for the looped target)?
2. **Rollback:** after rejected tokens, are KV writes of every repeat pass (virtual layers bound to real-layer caches),
   the indexer/DSA tail state, Engram, and any loop scratch restored correctly? Any state written per pass that lives
   past the step? Multi-row verify through T passes: positions, masks, per-pass KV slots.
3. **Refusals:** KV streaming, i8 KV, `--draft-coupling` refused with the loop; DFly2 declined when a core overlaps
   a DFly2 target layer (fallback to prompt lookup) — correct and complete? Anything else that should be refused?
4. **Loop off unchanged:** can any hunk change the loop-off path (spec on or off)? Does the fingerprint test catch it?
5. **Gate S design:** the author holds greedy spec-on vs spec-off to stock's own spec-on/off agreement instead of
   bit identity (6-row verify moves bits even in stock). Is that sound, and is the comparison batch-shape fair (note:
   M4 found 1 vs 8 clients changes text on 118/158 prompts with only 4 correctness flips)? Is the rejection stress
   run meaningful? Check `scripts/spec-check.sh` + `verdict-spec.py`: stock binary, `keptn/.home-spec`, card check
   03/09, heavy lock, servers stopped, nothing written into stock Radiance.
6. Tests: do the 8 CPU tests (incl. `loop_spec_test.cpp`, the four broken-plugin controls) actually exercise rollback?
   You may run host tests under the heavy lock (it may be held by the PM's GPU jobs; wait), your own build dir.

Deliverable: findings ranked blocker / should-fix / nit with failure scenarios and fixes; verdict "go for Gate S" or
"fix first"; 10-line report.
