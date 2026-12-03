# M2: untrained loop sweep on m350 (and M1 closed on m350). m2-runner, 2026-12-03 07:31-08:07 CT

## Verdict

- **M1 is closed on m350.** Gate 1 (a) passes bit for bit. Plain T=1 (`RADIANCE_LOOP_PASSES=1`) equals stock (no
  loop variables) on 4/4 greedy sha256 and 5/5 G0 traces (text, token ids, logprob bits, finish, count). Both runs
  used `RADIANCE_HY4_ENGRAM_EPS=f32`. Both also match mseries-serve's earlier m350-stock run (4/4, 5/5).
  **Fallback used:** the c9e93c74 base build no longer exists. The port reused `engine/.worktrees/c9e9/build`, and
  `engine/build` is 855f2b6b. So "stock" here is our build de153052 with no loop variables set, as the brief allows.
  The new m350 reference hashes are in `reference-m350.json`.
- **An untrained second pass hurts only a little.** On the items where baseline was not cut off by its token cap
  (74 of 80), baseline is 73/74:
  - λ=1 loses 3-5 items;
  - λ=0.5 loses 2-3;
  - T=3 at λ=0.5 loses 2 (core 21-30) or 4 (core 11-20).

  No config produced a degenerate output (empty, repeating or broken format). Every config's code stayed at 18-20/20.
  None of the differences is statistically meaningful: McNemar p = 1.0 everywhere, with 2-5 discordant items.
- **Damping 0.5 keeps the model near baseline:** 71/74 on both cores, against 70 (11-20) and 68 (21-30) at λ=1.
- **11-20 holds up about as well as 21-30.** 11-20 is ahead at λ=1 (70 vs 68), level at λ=0.5 (71 vs 71) and behind
  at T=3 (69 vs 71). The gap is ±2 items out of 74, in opposite directions, and is not a clear margin.
  **Recommendation: keep core 11-20** (plan rule: switch only on a clear margin).
- **No sign that the m350 core (layers 11-15 at 2.5 bits) is fragile.** Core 11-20 configs had 0 degenerate
  outputs and code at 20/20. Their right→wrong flips land on the same borderline items as 21-30's (gsm8k/806,
  logical_deduction/115).
- **Side effect: the loop makes answers terser.** Mean output falls from 136 tokens (baseline) to 108-125. Most
  wrong→right "fixes" come from this. 4 baseline items hit the cap (tracking_shuffled 42/64/75, HumanEval/124), and
  the shorter looped answers fit under it. They are cap artifacts, not reasoning gains; the cap-neutral view excludes them.
- **Speed, one client (128 tok):** baseline 54.6 tok/s, T=2 42.5-43.1 (-21%), T=3 36.2-36.7 (-33%). This matches
  mseries-serve (55.9 / 43.9).
- **Caveat:** this probe is a smoke test, not a quality measure. Baseline is near ceiling (91%), so a "clear margin"
  would need about 6 or more flips on 80 items. The tie says the two cores aren't far apart untrained. It does not
  rank them.

## Per-config results (all 80 items; paired against base)

| config | correct | math | reasoning | code | r→w | w→r | McNemar p | same text as base | mean tok | cap hits | c1 tok/s | probe wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (T=1, loop vars unset) | 73/80 | 29/30 | 25/30 | 19/20 | — | — | — | 80/80 (rep 2) | 136.4 | 6 | 54.6 | 200 s |
| c11-l1 (11-20, T=2, λ=1) | 73/80 | 29/30 | 24/30 | 20/20 | 4 | 4 | 1.0 | 9 | 117.9 | 6 | 43.1 | 221 s |
| c11-l05 (11-20, T=2, λ=0.5) | 73/80 | 29/30 | 24/30 | 20/20 | 3 | 3 | 1.0 | 18 | 123.1 | 7 | 43.0 | 229 s |
| c21-l1 (21-30, T=2, λ=1) | 72/80 | 27/30 | 27/30 | 18/20 | 5 | 4 | 1.0 | 6 | 109.7 | 3 | 42.7 | 204 s |
| c21-l05 (21-30, T=2, λ=0.5) | 73/80 | 29/30 | 25/30 | 19/20 | 2 | 2 | 1.0 | 12 | 124.5 | 6 | 42.5 | 229 s |
| t3-21-30-l05 (T=3, λ=0.5) | 73/80 | 28/30 | 25/30 | 20/20 | 2 | 2 | 1.0 | 6 | 108.3 | 5 | 36.2 | 239 s |
| t3-11-20-l05 (T=3, λ=0.5) | 72/80 | 29/30 | 23/30 | 20/20 | 5 | 4 | 1.0 | 8 | 117.0 | 7 | 36.7 | 258 s |

Cap-neutral view (`capneutral.txt`): the 74 items where baseline did not hit its cap.

| | base | c11-l1 | c11-l05 | c21-l1 | c21-l05 | t3-11-20 | t3-21-30 |
|---|---|---|---|---|---|---|---|
| correct / 74 | 73 | 70 | 71 | 68 | 71 | 69 | 71 |
| r→w / w→r | — | 4 / 1 | 3 / 1 | 5 / 0 | 2 / 0 | 5 / 1 | 2 / 0 |

Flipped items (right→wrong): gsm8k/test/806 (5 of 6 configs), bbh/logical_deduction_five_objects/115 (4),
tracking_shuffled/203 (3), web_of_lies/83 (3), multistep_arithmetic_two/47 (2), date_understanding/234,
gsm8k/551, HumanEval/56 and /156 (1 each, all in c21-l1).

Degenerate outputs: none in any loop config. The only flag anywhere is baseline's tracking_shuffled/75: a
cap-truncated position list, not a loop effect. `no-answer-line` counts equal the cap hits on tracking items.

`/graph` loop notes (each `runs/<case>/loopnote.txt`): base, s0-stock and s0-t1 have none (42 notes). Each loop case
has the expected note, e.g. `Hy4 loop: layers 11-20, 2 passes, block, damping 0.5, route fresh, Engram anchor` (43
notes). The Engram sits at layers 1/11/21/31, so `anchor` is valid for both cores.

## Probe set (`probes.jsonl`, ids in `probe-ids.txt`; M4 must exclude these)

There are 80 items (seed 20261203, `scripts/build_probes.py`), fetched from the HF datasets-server and cached in
`.cache/ds/`:
- GSM8K test, 30 items: numeric answer; brief working allowed, then `Answer: N`; cap 320 tokens.
- BBH, 5 tasks × 6 = 30 items: logical_deduction_five_objects, tracking_shuffled_objects_five_objects,
  date_understanding, multistep_arithmetic_two, web_of_lies; exact match; cap 256.
- HumanEval, 20 items: the dataset's own `check()`, run in bwrap with no network, read-only /usr, rlimits and a 10 s
  timeout; cap 384.

Decoding: greedy (T=0, seed 12345), thinking off (`enable_thinking: false`, `reasoning_effort: none`), one client,
sequential. Scorer self-test (`score.py selftest`): 20/20 canonical HumanEval solutions pass, stub solutions fail,
and every gold answer parses. Baseline was run twice in the same start: 80/80 identical texts, so a flip is not
run-to-run noise.
**Known limit:** the 256-token cap cuts 5 of 6 tracking_shuffled items at baseline. For a sharper M4-style eval,
raise the cap to ~512 there.

## Run facts

- Setup: build `engine/.worktrees/c9e9/build` @ de153052; config `ref/mseries-scripts/fork-tp2-nospec-m350.yaml`;
  TP2 on HIP 0+2. The server log confirmed cards 0000:03 and 0000:09 in every case. HIP 4 was never used.
- Lane: ROCm core-10.1 (as Gate 1). The heavy lock was held 07:31:25-08:02:06 and again 08:02:08-08:06:59; the second
  session was queued T=3 on core 11-20.
- Starts: 9 server starts in all (s0-stock, s0-t1, base, 4 × T=2, 2 × T=3), each READY on try 1 in 26-29 s. There
  was 0 SIGSEGV, 0 `E` lines and 0 failed steps, and every server was stopped. Peak host RSS was 105.6-108.2 GiB.
- Drive temps peaked at SERVE 53°C, Windows 50°C, Ubuntu 45°C (`temps.log`).

## Deviations

1. Stock = loop build with no loop variables (no c9e93c74 build exists; see the verdict).
2. The T=3 pick rule (`analyze.py pick`) chose 21-30 on a one-flip tie-break (2 vs 3 right→wrong at λ=0.5). That
   is not a clear margin, so I also ran T=3 on 11-20 at λ=0.5 for a fair pair (+5 min GPU; total ~36 min).
3. The degenerate-output heuristic was tightened after the baseline run: markdown `---` and `\]` lines had been
   flagged as repetition, so repeated lines now count only at 20+ characters. Every run was regraded offline with
   the final scorer; correctness was unaffected.

## Files

- `runs/<case>/`: `probes.jsonl` (raw), `probes.graded.jsonl`, `throughput-1.json`, `server.log`,
  `loopnote.txt`, `graph.json.gz`, `memory.txt`, `steps.log`, `env.txt`.
- `runs/s0-*/`: `code000-probe.json` and `p1-*.json` (the Gate 1 (a) evidence).
- Top level: `results.json`, `results.md`, `capneutral.txt`, `reference-m350.json`, `m2.log`, `m2b.log`,
  `temps.log`.
- `scripts/`: `m2.sh` (driver), `build_probes.py`, `run_probes.py`, `score.py`, `analyze.py`, `capneutral.py`.
- `ref/`: copies of the reused m1-runner, Gate 1 and mseries-serve scripts and prompts.
