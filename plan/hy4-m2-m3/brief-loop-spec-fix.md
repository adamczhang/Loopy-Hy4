# Brief: loop-spec-fix (Opus) — fix the Gate S driver (and small plugin/doc items) from the review

Read `brief-common.md`, `brief-resume-common.md` (ignore the "PM is running M2" line), `brief-loop-spec.md`, then the
review `out/loop-spec-review/REVIEW.md` and the author's `out/loop-spec/` (DESIGN.md, PORT.md, gpu-check.md, scripts/).
Code: `keptn/.worktrees/spec` (branch `hy4-loop/spec` off `8452620`, uncommitted). Outputs: update `out/loop-spec/`
in place; add `out/loop-spec/FIXES.md`. No commits, never push, no servers; GPU only as allowed below.

## Fix
- **B1:** `t2-half-ngram` must set `RADIANCE_HY4_DFLY=0` (keptn's plugin ignores the engine's no-drafter flag).
  Check every case's drafter env so each case runs the drafter it claims.
- **B2:** add a long-prompt leg past 512 (sliding window wrap) and past 2048 (sparse selection), e.g. the ~6.7K-token
  `pf6` prompt the reviewer names, with refeed checks, for stock, loop spec-off, loop spec-on and the rejection stress.
- **S1:** every loop YAML sets `num-speculative-tokens` explicitly (0 where spec is off); note the default change in
  PORT.md.
- **S2:** the verdict compares per prompt (which prompts match, not a count), records the logprob margin at the first
  divergence, and calibrates the rejection-stress run against a stock rejection-stress run. Compare like batch shapes
  only (M4 saw 1 vs 8 clients change text on 118/158 prompts with 4 correctness flips).
- **S3:** PORT.md says plainly what the CPU tests do and do not prove; add a CPU check that the Engram history advances
  once per step under speculation if it is cheap.
- **S4:** `spec-check.sh` takes the heavy lock itself (or is documented as run under it) and only then writes the holder.
- **N3:** add one TP1 case (single card HIP 0, bus 03) with spec on + refeed, if m350 fits one card at all; if not, say so.
- Fix any other nits that are cheap.

You may run short CPU builds/tests under the heavy lock (the PM's GPU jobs hold it at times; wait). No GPU runs: the PM
runs Gate S. Deliver the updated scripts + gpu-check.md (time estimate) and the 10-line report.
