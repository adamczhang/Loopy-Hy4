# Brief: gates-diag (Opus) — why Gate S (B) fails at TP2

Read `brief-common.md` in this folder first, then `out/loop-spec/gpu-check.md` (pass rules), `out/loop-spec/FIXES.md`,
`DESIGN.md`, `PORT.md`. Outputs: `plan/hy4-m2-m3/out/gates-diag/DIAG.md`. **Desk only: no GPU, no servers, no edits
to keptn or the drivers, no commits.** The GPUs are running the TP4 gates (`out/tp4-gates/`); read their results
when they land (`gpu.log`, `gpu/verdict*.txt`) and fold them in.

## Facts

Gate S at TP2 ran 11:24-11:49 AM (`out/loop-spec/gpu/`, log `gpu.log`). Its `spec-metrics.py delta` read labelled
counters as 0, so the PM rescored it into `out/loop-spec/gpu-fixed/` with the fixed copy from `out/tp4-gates/scripts/`
(`rederive-tp2.sh`); use `gpu-fixed/verdict.txt`. Result: **(A) PASS, (B) FAIL, (D TP1) NO-FIT**. In (B):
- `t2-half-off -> t2-half-spec`: 4 of 10 prompts differ; **g0-1 CLEAR @1 (margin 0.899; stock same)**; the rest near ties.
- `t3-half-off -> t3-half-spec`: **greedy-1 CLEAR @57 (0.901; stock differs)**; the rest near ties.
- `t2-half-off -> t2-half-ngram`: FAIL (see lines ~29-33).
- refeed short: 40/41 agree, 1 miss at margin ~0.24 in t2-half-spec, t3-half-spec and t2-half-sabotage → FAIL.
- Acceptance (fixed): stock-spec 0.441, t1/controls 0.19, T=2 0.20, T=3 0.22; sabotage 0.0 with thousands of drafts.
- mixed cases fail (informational at TP2 too); TP1 does not fit one 32 GB card (expected; the pilot is MI300X).

## Questions (file:line evidence; the keptn branch is `hy4-loop/spec`, commit `b22049d`)

1. The divergence at **token 1** (g0-1, T=2, stock same): the first decoded token should not depend on speculation.
   What differs before it — the prefill graph with DFly2 on (hidden-state taps at 25/29/33/37/41, kernel choice,
   batch rows), or the first verify step? Is it a real bug in the loop + speculation path or a bits-level effect
   that stock merely did not show on that prompt?
2. greedy-1 @57 at T=3 (stock also differs on that prompt): a large-margin flip downstream of a near-tie, or a
   rollback error (per-pass KV, indexer state, Engram history)?
3. The refeed misses: same position in all three cases including sabotage — what is it, and is the rule right?
4. Why ngram fails; why loop acceptance (~0.2) is about half of stock's (0.44) — expected (DFly2 trained on the
   non-loop model's hidden states) or a sign of a wrong tap?
5. Verdict: real defect (where, fix) vs gate rule too strict (what rule, justified by stock's own behaviour). Do not
   relax anything yourself. Propose the smallest GPU check that would settle it, with a time estimate (TP4 preferred).

Report in the 10-line format.
