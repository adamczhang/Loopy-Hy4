# Review: m4-prep (pilot data pipeline on m350, desk part)

m4-prep-review, 2026-12-03. This was a read-only review with light CPU checks only. I reviewed the worktree
`~/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea` (branch `t3/m4-prep-implementation`, base `d000202`,
uncommitted) and the outputs in `out/m4-prep/`. Paths starting `loop_data/` are in that worktree. Scratch scripts are in
the session scratchpad and are not kept.

## Verdict

The frozen files are intact: `SHA256SUMS` passes, held-out ∩ probe = 0, M2 ids = 0, and pool ∩ eval ids = 0. The m350
YAML, sampling settings and resume logic are correct. All 34 unit tests pass, including the 6 that m4-prep deselected.

**Not ready to run as written.** Two blockers:
- **B1:** the pool order collapses the training mix when collection stops early.
- **B2:** the scorer marks common answer formats wrong. This would bias the paired verdict, because M2 showed the loop
  changes answer style.

Five more should-fix items:
- the expected 50-70% baseline is implausible;
- some code and math golds are wrong;
- the 13-gram filter drops code prompts on boilerplate text;
- the 5M *active*-token target overshoots the pilot by about 2.5x;
- the evaluation cap is tied to the 2,048-token training row.

All of these are cheap desk fixes, and no GPU time is lost yet.

## Findings (most severe first)

### B1 (blocker). The pool is ordered by bucket, so an early stop gives a math+chat-only training set
`loop_data/pool.py:332` takes the lowest-hash ids per bucket (`sorted(eligible)[:quota]`), and `pool.py:388` sorts the
output by id. The large sources (OpenMathInstruct-2 at 1M rows, UltraChat at 200k) therefore all have ids that start
`0`/`1`. The small sources (QASC, TACO) spread over the whole hex range.

Measured in `pilot-pool.jsonl` (train split, blocks of 4,000):

| rows | math | chat | science | code |
|---|---:|---:|---:|---:|
| 0-3,999 | 3,158 | 753 | 73 | 16 |
| 4,000-7,999 | 3,173 | 730 | 74 | 23 |
| 8,000-11,999 | 2,971 | 909 | 94 | 26 |
| 12,000-15,999 | 0 | 2,120 | 1,469 | 411 |
| 16,000-19,564 | 0 | 0 | 2,082 | 1,483 |

The first `collect --split train --max-new 2000` batch (`RUNBOOK.md:57`) has 1,567 math, 384 chat, 38 science and
11 code rows.

- **Failure scenario:** the runbook stops at `pilot_tokens_met` (`gate2.py:91`). With about 12k attempts that point
  arrives before the science/code tail, so the shards are about 80% math and 0.5% code. Batch 1's throughput and yield
  re-estimate, and its stop-rule check, cover math and chat only. Code strata never reach 50 attempts until the end.
- **Fix:** emit the pool in a salted-hash order, e.g. `digest("hy4-m4-order" + id)`, or interleave buckets by quota
  share. Then rebuild and re-hash. Add a test that any prefix of 2,000 train rows is within a few points of the full
  bucket mix.

### B2 (blocker for the M8/M10 verdict; not for collection). The scorer rejects common correct formats
In `loop_data/evaluation.py:168-170`, the `exact` check is `normalized(final_text(...))`, which only casefolds and
collapses whitespace. In `verify.py:32-46` and `:79-89`, `math_match` takes the last line only. I ran these through
`correctness()`:

| gold | model writes | scored |
|---|---|---|
| `(D)` | `Final answer: D` | wrong |
| `(D)` | `Final answer: (D) hexagon` | wrong |
| `(D)` | `**Final answer: (D)**` or `Final answer: **(D)**` | wrong |
| `] ] )` | `Final answer: ]])` | wrong |
| `apple banana cherry` | `Final answer: apple, banana, cherry` | wrong |
| `2` | `Final answer: **2**` | wrong |
| `2` | `Final answer: x = 2` | wrong |
| `1/2` | `\boxed{\frac12}` | wrong |
| `100` | `100^\circ` | wrong |
| `5` | `\$5` | wrong |

864 of the 2,316 reasoning items are multiple choice with `(X)` golds: geometric_shapes, penguins, colored_objects and
temporal_sequences.

- **Failure scenario:** M2 found the loop makes answers terser (136 → 108-125 tokens) and changes the text on 62-74 of
  80 items. If T=2 drops the bold or the parentheses more or less often than T=1, McNemar counts format changes as
  wins or losses. That can produce a "+2 points" (or a loss) that is only a format effect. `score()` reports only
  `correct`/`wrong`, so the runbook's "format failures" cannot be told apart (`evaluation.py:173`).
- **Fix:**
  - Strip markdown emphasis.
  - For MC families, accept a letter with or without parentheses, optionally followed by the option text (reuse
    `mc_match`).
  - Compare dyck answers without spaces, and strip commas for word_sorting.
  - For math, strip `\text{}`, units, `^\circ`, `\$`, a leading `var =`, and handle `\frac12`.
  - Add an `unparsed` outcome separate from `wrong`.
  - Unit-test each row of the table above.
  - Regrade both arms with the same scorer version, and record the scorer hash in the metrics.

### S1 (should-fix). The 50-70% m350 baseline is unlikely: expect about 75-88%, with saturated families
My per-domain estimate for direct greedy decoding (judgement, from M2's 91% and typical 2026 flash-model scores):

| domain | share | estimated accuracy |
|---|---:|---:|
| MATH L3-5 | 48.6% | 80-90% |
| BBH (10 families) | 41.6% | 85-92% |
| TACO | 9.7% | 25-45% |

That gives about **0.77-0.87 overall**. Six BBH families are likely ≥90%: boolean_expressions, navigate,
object_counting, penguins, colored_objects and temporal_sequences. They make up 1,348 items, or 24% of the set. They
add no discordance and dilute a gain concentrated on hard items.

**Contamination against pretraining:** MATH test (2021), BBH (2022) and TACO test (2023) are public and old. Hy4 has
almost certainly seen them, and the 13-gram check cannot test this. Memorised items rarely move with extra passes,
which also dilutes the effect.

- **Fix:**
  - Keep the 158-item calibration run as the first GPU step (the runbook already has it).
  - If calibration lands above 75%, replace the saturated BBH families with fresh, procedurally generated instances
    from the same generators. This makes them contamination-free and allows any size or difficulty, e.g. seven-object
    tracking and deduction, longer dyck, multistep arithmetic.
  - Optionally add post-release contest items for math and code (e.g. 2026 AIME/HMMT, Codeforces after Hy4's release).
  - Report the per-family baseline and drop families above 95%.

### S2 (should-fix). Code checks fail correct answers on about 14% of code items; the 2 s wall timeout adds noise
Of the 542 held-out code items:
- 64 statements accept any valid answer ("print any", "if there are multiple…");
- 11 accept a float tolerance ("absolute or relative error").

Fixed-output comparison (`verify.py:137`) fails correct alternative answers on these. The sandbox's 2.0 s *wall*
timeout (`verify.py:103`, `subprocess.run(timeout=…)`) is used to grade Python solutions to competitive problems.

- **Failure scenario:** a correct T=2 solution prints another valid answer and fails. Grading under load (8
  concurrent bwraps, or grading while the server runs) flips borderline-speed solutions between runs. That inflates
  discordance and pushes it toward noise.
- **Fix:**
  - Drop the 75 multi-answer and float items, or write per-item checkers.
  - Grade sequentially, on an idle CPU, after the GPU run.
  - Keep the CPU limit but give wall time 2-3x headroom, and use CPU time as the criterion.
  - Grade the base run twice and report flakiness (the target is 0 flips).

### S3 (should-fix). Some math golds are wrong (multi-answer problems)
`evaluation.py:32-43` (`boxed_number`) takes the **last** boxed number. Five held-out solutions have more than one
distinct box: test/2656, 333, 4060, 414 and 4559. Two of them are definitely wrong:
- test/414 (`√(3x+6)=x+2`, "if there are multiple solutions … separated by commas"): gold `1`, true answer `-2, 1`;
- test/4559: gold `2`, boxes `-1`, `2`.

In a random sample of 30 math items, I re-derived the gold for 18 by hand. 17 were correct and one was wrong (414).

BBH golds were recomputed by program for boolean_expressions, word_sorting and dyck_languages: **726/726 correct**.

For TACO, every retained item passed a published reference on all 8 cases in the sandbox, so its golds are
self-consistent. S2 covers its remaining risk.

- **Fix:** reject solutions with more than one distinct boxed value, and reject prompts that ask for "all
  solutions … separated by commas" unless the answer is a single value.

### S4 (should-fix). The 13-gram decontamination drops about 900 code prompts on I/O boilerplate
The pool's `evaluation_overlap` drop count is 963 for code (`pool.py:347`; any single shared 13-gram,
`pool.py:150,158`). I re-ran the overlap on all 3,483 code candidates against the eval stems:
- 1,028 overlap;
- **925 share less than 10% of their 13-grams** with any eval item. Examples: "the first line contains a single
  integer t 1 le t le 10 4 the number of…" and "integer t denoting the number of test cases the description of t test
  cases follows";
- 62 are real duplicates (≥50% shared);
- 41 are partial.

This, not source scarcity, is the main reason code is 10.0% of train (1,959) against data.md's 25%. The filter is
conservative, so this is not contamination, just lost data.

- **Fix:** run the n-gram check on the statement with the Input/Output/Constraints/Examples sections stripped, or
  require ≥3 shared 13-grams or ≥10% shared. Keep the exact-hash and canonical-URL checks. Then re-check the 141 math
  drops the same way.

### S5 (should-fix, PM decision). The 5M **active**-token target is about 2.5x what the 150-step pilot uses
`gate2.py:12` sets `PILOT_ACTIVE_TOKENS = 5_000_000` and counts non-pad tokens. The trainer stores **one document per
padded 2,048 row** (`trainer/src/loop_trainer/data.py:151`), and `tokens_per_step` is 32,768. So a step is 16 rows,
and 150 steps are **2,400 rows**. The plan's "~5M tokens" is 150 × 32,768 = 4.9M row slots, padding included.

At about 700-900 active tokens per kept row, 5M active tokens is about 6-7k rows.

- **Fix:** make the Gate 2 target a row count, e.g. **≥2,600 kept train rows** (2,400 + ~10% margin) with the
  intended bucket and mode mix. Report active tokens as information. Further collection can continue after Gate 2 as
  the M8 top-up, so extra rows are not wasted.

### S6 (should-fix). The evaluation response cap depends on prompt length (it inherits the 2,048-token training row)
`__main__.py:112` forces `sequence_length = 2048` for every `collect`, and `collect.py:177` lowers the cap to
`2048 − prompt − 1`. On the held-out set, 528/542 code items get a cap under 1,800 (median 1,469, minimum 521), as do
110 math items. Cap hits count as wrong (`evaluation.py:159`). M2 showed that the shorter looped answers turn cap hits
into "fixes".

- **Fix:** add an eval mode (e.g. `--sequence-length 6144`, uniform `--max-tokens 3072`) separate from the training
  limits. Report cap hits per arm, and the cap-neutral paired result on jointly uncapped items, next to the primary
  result.

### S7 (should-fix). The evaluation runbook uses `--clients 1` (`RUNBOOK.md:91`), which costs 27-59 GPU h
See the cost table below. Batching up to 8 clients changes greedy output only if the engine is not batch-invariant.

- **Fix:** run the 158 probe items at 1 and 8 clients and compare texts. If they are identical, evaluate at 8 clients.
  If not, either accept the extra noise (it is symmetric, so it costs power but adds no bias), or pay for one client
  on the final verdict run only.

### Nits
- **N1:** `RUNBOOK.md:32` sets `ROCM_PATH=/opt/rocm/core-10.1`, but brief-common says ROCm 10.2. 10.1 matches the
  de153052 build and M2's `m2.sh:42`, so the runbook is right. Correct the brief.
- **N2:** `tests.log` records "28 passed, 6 deselected". The 6 are the loopback-stub tests (the `study` fixture and
  preflight), not GPU tests. In this review **all 34 pass in 2.5 s**. Record the full run.
- **N3:** `REPORT.md:15` and `RUNBOOK.md:99` assume 25% discordance. M2 measured 5-11% (4-9 of 80) at a 91% baseline.
  See the recomputed table.
- **N4:** pool "difficulty" for math is source style (`math_competition_style`/`gsm8k_style`), not difficulty. The
  stop rule cannot see an easy-skew inside OpenMathInstruct-2. Use trace length and the truncation rate by mode as the
  proxy (the audit already reports them).

## 1. Held-out validity

| check | result |
|---|---|
| Contamination vs pool | 13-gram on word tokens. Any one shared 13-gram excludes; short prompts (<13 words) use 8-grams and variants. Exact hash and canonical problem URL are also checked. Direction: pool filtered against frozen eval, M2 and BetterBench. Sound, but over-aggressive on code (S4). |
| Contamination vs pretraining | Not testable here. All three sources are old public benchmarks (S1). |
| Gold answers | MATH: 1 wrong in 18 hand-checked; ≥2 known-wrong multi-answer items (S3). BBH: 726/726 recomputed. TACO: reference-consistent; ~14% multi-answer or float (S2). |
| Checkers | Format false negatives (B2); cap depends on prompt length (S6). |
| Sandbox | bwrap `--unshare-all` (no network, no pid/ipc), `--disable-userns`, `--cap-drop ALL`, clearenv. Read-only `/usr/lib` and python only, no `/proc`, root remounted read-only. prlimit AS 256 MiB, CPU 2 s, fsize 256 KiB, nofile 64. `RLIMIT_NPROC=0` inside (no fork or thread bombs), `--die-with-parent`, wall timeout. **Safe enough for model-written code** (residual risk: kernel exploits). Only the wall-timeout noise matters (S2). |
| 50-70% baseline | Unlikely: expect 0.77-0.87 (S1). Calibrate on the probe first. |

## 2. Size and cost

**Power** (two-sided α = 0.05, +2 points, paired, n = (1.96√q + z_β√(q−0.0004))² / 0.0004):

| discordance q | n for 80% | n for 85% | power at 5,565 | power at 2,800 |
|---:|---:|---:|---:|---:|
| 0.10 | 1,960 | 2,241 | 99.7% | 92% |
| 0.15 | 2,941 | 3,364 | 97% | 78% |
| 0.20 | 3,922 | 4,486 | 92% | 66% |
| 0.25 | 4,903 | 5,608 | 85% | 56% |

M2's 5-11% came from untrained loops on a 91% baseline. With a baseline of about 80% and a trained adapter, **expect
q ≈ 0.10-0.20**. The current 5,565 items keep ≥85% power up to q = 0.25.

**GPU hours per full held-out pass** at m350 TP2. Assumptions:
- 8-client aggregate of 276-384 tok/s for T=1;
- T=2 at −21% and T=3 at −33% (M2's one-client ratios);
- output of 250-550 tokens per item, central 400 (direct mode; MATH L5 and TACO are long, BBH is short).

| | T=1 | T=2 | T=3 | all three |
|---|---|---|---|---|
| 8 clients, 400 tok | 1.6-2.2 h | 2.0-2.8 h | 2.4-3.3 h | **6.0-8.3 h** |
| 8 clients, 250-550 tok | 1.0-3.1 h | 1.3-3.9 h | 1.5-4.6 h | 3.8-11.6 h |
| 1 client (runbook), 400 tok | 11.3 h | 14.4 h | 16.9 h | **42.7 h** |

T=1 is bit-identical to stock, so its run is done once and reused for every variant.

**Recommendation:** keep the frozen 5,565 items (after the S2/S3 removals, about 5,480). Stage the work:
1. **Probe (158 items):** baseline and scorer check, about 10 min at 8 clients.
2. **M8 development:** a fixed, salted half, A (~2,750 items). Use it for the T=2/T=3 go/flat call and the one
   retry choice. That is 78-92% power at q = 0.10-0.15, and about 3-4 h for all three passes.
3. **M10 verdict:** the full set, with one pre-registered primary test (T=2 vs T=1, all items). Report half B alone
   as a sensitivity check, since half A informed the choices.

Staging saves about half of the M8 GPU time and keeps the final test clean. If calibration shows q ≤ 0.12, the full
set is more than needed, but it is cheap at 8 clients, so don't shrink it.

## 3. Pilot pool

- **Counts:** 19,565 train prompts, split 9,783 direct and 9,782 thinking. Within each bucket the split is balanced
  (math 4,651/4,651; chat 2,256/2,256; science 1,896/1,896; code 980/979). The pool also holds 817 NLL rows and 201
  probe rows.
- **Exact dedup and URL dedup:** work. The `cross_split_overlap` drops (673) are within-pool near-duplicates.
- **Source mix (train):**

  | bucket | share | data.md target |
  |---|---:|---:|
  | math | 47.5% | 40% |
  | science | 19.4% | 15% |
  | chat | 23.1% | 20% |
  | code | 10.0% | 25% |

  Code is low mainly because of S4. APPS adds only 109 rows.
- **Difficulty:** code strata are well spread (EASY 367 … VERY_HARD 245, plus 541 unknown). Math has no real
  difficulty label (N4).
- **Prompt length:** fine. Only 80 code prompts leave a response cap under 1,000 tokens.
- **Stop rule:** plan.md M4.3 and data.md give no thresholds. They come from data FIXES H1. Gate 2 pauses on:
  - a source or difficulty drop rate more than 20 points above its peers (≥50 attempts per group);
  - truncation over 15% in any stratum;
  - any terminal error.

  These rules are reasonable and match plan.md's intent ("stop rule on skew"; risk "data skews toward easy
  problems"). They only work once B1 is fixed: with the current order, code strata reach 50 attempts only after about
  15k prompts. Even after the fix, a 2,000-prompt batch holds about 12 code rows per difficulty × mode, so code
  checks become meaningful from about batch 4. The runbook should say so.

## 4. Runbook

- **YAML:** `radiance-m350.yaml` is byte-identical to `hy4-serve-g0/out/mseries-serve/scripts/fork-tp2-nospec-m350.yaml`
  (empty diff). It has `kernels: libr4d_hy4flash,libavx,exl3i`, tp 2, port 18381, and the m350 path. The launch sets
  `HIP_VISIBLE_DEVICES=0,2` (buses 03/09, the x8 pair), `RADIANCE_HY4_ENGRAM_EPS=f32`, the c9e9 build at de153052, an
  unset loop env (T=1), the heavy lock, and a PCI-bus check. **Matches the engine notes.**
- **Sampling:** `collect.py:23` uses temperature 0.9, top_p 1.0, top_k off, min_p 0 and repetition penalty 1. This
  matches Tencent's card ("Recommended sampling parameters: temperature=0.9, top_p=1.0"; `generation_config.json`
  temperature 0.9, top_p 1, top_k −1), which I checked on huggingface.co/tencent/Hy4-flash.
- **Resume:** works.
  - SQLite commits per result, and completed ids are skipped.
  - A config fingerprint (pool hash, endpoint, teacher, request, tokenizer) refuses a mismatched journal.
  - An flock blocks a second collector.
  - The output is rewritten from the journal.

  The resume tests (`test_dry_run_resume_to_fixed_shards`, `test_retry_and_resume_after_failed_request`,
  `test_top_up_selectors_preserve_resume`) pass. Terminal failures are journaled and never retried. That is by
  design, but a systemic outage leaves holes, which the runbook handles with a fresh journal.
- **Collection time, 5.8-8.1 h vs plan.md's ~2-2.5 h.** plan.md carried over data.md's figure: 2.7M response tokens
  ÷ **700 tok/s (u3, TP4, 16 clients)** ≈ 1.1 h, then ×2 for 50% yield, for the old **100-step, 3.3M** pilot. m4-prep
  computes 5M *active* × 0.8 response share ÷ 0.5 yield = 8M generated ÷ **276-384 tok/s (TP2, 8 clients)**. The gap
  has three factors:
  - throughput 1.8-2.5x lower;
  - a 1.5x larger target (150 steps);
  - the active-token reading.

  m4-prep's arithmetic is right for its target, and the plan's figure is stale. **The right number is about 3-4 h**
  once the target is fixed as rows (S5): ~2,600 kept rows ÷ ~0.55 row yield ≈ 4,700-5,200 attempts × ~750 generated
  tokens (direct ~400, thinking ~1,100) ≈ 3.5-3.9M tokens ÷ 276-384 tok/s = **2.6-3.9 h**, plus prefill and restarts.
  Keeping 5M active tokens means 6-8 h. Replace either number after batch 1, which only reflects the real mix once B1
  is fixed.

## 5. Tests

There are 34 tests and all pass (2.5 s, light CPU). The 4 new tests in `test_m350_pilot.py` cover:
- boxed-number extraction and one dyck exact case;
- code-case selection (bounded, distinct, length-spanning) and URL canonicalisation;
- McNemar against the exact binomial and the same-id check;
- tokenizer pins, and that Gate 2 reads the final shards, flagging skew and truncation.

The changes in `test_pipeline.py` add the codec-based tokenizer-ineligible filter. The 6 "server-backed" tests use an
in-process loopback stub, not Radiance or a GPU, and pass here. They cover dry-run and resume, retry after a failed
request, systemic-failure checkpointing, top-up selectors, the hy4 payload (card sampling and ID request), and the
preflight token comparison.

Gaps:
- no test of `evaluation.build` (exclusion and decontamination on fixtures) or `score()` end to end;
- no format-variant tests (B2);
- no multi-box rejection test (S3);
- no pool-order or mix test (B1);
- no test of the eval cap (S6).
