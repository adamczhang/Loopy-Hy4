# Brief: drift40 (Opus) — a larger-sample Gate S drift run (TP4, then TP2)

Read `brief-common.md`, then `out/gates-v2/gpu-check.md`, `out/gates-v2/scripts/verdict-v2.py` and
`out/gates-v2/gpu-tp4/verdict-v2.txt`. Outputs in `plan/hy4-m2-m3/out/drift40/`. **No GPU, no servers, no commits;
never edit existing drivers or verdicts** (copies only). Other GPU jobs are queued; don't touch their files.

## Why (Adam approved, 2026-12-03 ~12:20 PM)

Gate S rule v2 at TP4: rollback exact at T=2 and T=3, but DRIFT fails — loop/stock T=2 p99 ×1.22, T=3 p90 ×1.13 and
max ×1.20 — from only 298-611 near-tie samples over 10 prompts (at TP2 the loop was ×0.57-0.88). The PM's read is
that the 10% tolerance is tighter than the sampling noise. Settle it with ~4× the data; **the rule is not changed**.

## Task

1. Driver `scripts/drift40.sh`, a cut-down copy of `out/gates-v2/scripts/followup.sh` (same lock, holder note,
   foreign-server refusal, card map, temperature pause, stops every server). Cases, each spec off and spec on with the
   same YAMLs as the TP4 gates: stock, loop T=2 λ=0.5, loop T=3 λ=0.5. Only the short greedy leg (`gshort` with top-5
   logprobs, as `spec-probe.py` does), on **40 prompts**: the existing 10 plus 30 more varied ones (math, code,
   reasoning, chat) drawn from the M4 probe set `out/m4-prep-v3/probe.jsonl` (held-out prompts are fine for this;
   say which ids). Same token length as the original short leg. `TP=2` mode for HIP 0,2 too.
2. Verdict copy `scripts/verdict-drift40.py`: the v2 DRIFT rule unchanged (p90/p99/max, ±10%), plus a bootstrap 95%
   interval for each loop/stock ratio, so we can see whether ×1.2 is within noise. Print per TP and depth.
3. Estimate (target ≤ 15 min at TP4: 6 server starts at ~40 s + generation), `gpu-check.md` with the command.

Report in the 10-line format.
