# Gate S (B) at TP2: why it fails (gates-diag, 2026-12-03, desk only)

Data: `out/loop-spec/gpu-fixed/` (rescored verdict). Engine: stock Radiance v2.4.1 + keptn `hy4-loop/spec` `b22049d`.
Scripts (stdlib, read-only on the data): `scripts/pos.py` (top-5 per position), `drift.py`, `early.py`, `dist.py`
(the shift in the top-1/top-2 logprob gap between two runs over their shared prefix: `python3 dist.py <gap cap>`).

**Verdict: the gate rule is too strict. I find no defect.** Every (B) failure is a numeric flip that comes from the
batch shape (6-row verify vs 1-row decode), with shifts in the range stock's own spec-on/off pair shows. That
pair would itself fail the rule. The rollback evidence at T=2 is bit-exact. One gap remains: T=3 has no sabotage case.

## 1. g0-1 diverges at token 1 (T=2, stock same)

| Run (g0-1, position 1) | Token 2227 | Token 13 | Gap (2227 minus 13) |
|---|---|---|---|
| `t2-half-off` (1-row decode) | -0.354 | -1.253 | **+0.899** |
| refeed: cold prefill of P+G[:1] (44 rows) | | | **+0.239** |
| `t2-half-spec` (6-row verify, row 0) | -0.710 | -0.702 | **-0.008** |
| `t2-half-sabotage` (6-row verify, garbage drafts) | -0.710 | -0.702 | -0.008 (bit-identical to spec) |
| `t2-half-ngram` (no draft yet, so a 1-row decode) | -0.354 | -1.253 | +0.899 (bit-identical to off) |

- **The prefill is not the cause.** Position 0's top-5 is bit-exact between off and spec in 10/10 prompts for stock,
  T=2 and T=3. So the prefill with DFly2 on (taps at Lkv 25/29/33/37/41 written past the committed end,
  `hyv4flash_dfly.h:12,30`) changes nothing that the target reads.
- **The first verify step is the only difference:** the same math in a 6-row block instead of 1 row. When the shape
  is equal, the bits are equal: ngram's 1-row steps match off exactly, and sabotage's 6-row steps match spec exactly.
  Three shapes give three gaps (+0.90 / +0.24 / -0.01). The difference comes from the kernel band at each row count.
  DESIGN.md:94 predicted this ("a 6-row verify can pick other kernel bands than a 1-row decode").
- **Stock shows the same effect** (`dist.py`; positions on the shared prefix, gap shift |Δ(top1−top2)|):

  | Pair | n | p50 | p90 | p99 | max | Near ties (off gap < 1): p90 / max |
  |---|---|---|---|---|---|---|
  | stock-off → stock-spec | 574 | 0.16 | 0.51 | 1.07 | **2.28** | 0.40 / 0.83 |
  | t2-half-off → t2-half-spec | 406 | 0.15 | 0.44 | 0.91 | 1.61 | 0.35 / 0.91 |
  | t3-half-off → t3-half-spec | 347 | 0.17 | 0.42 | 0.82 | 1.30 | 0.50 / 1.30 |

  At position 1, stock's own gap moves by up to 0.49 (g0-4) and at position 2 by 0.55 (g0-1), on prompts where it
  did not flip. g0-1's 0.907 shift at T=2 is in the same tail. The prompt had a weak lead to begin with: the untrained
  T=2 λ=0.5 loop changed stock's answer (13 by 1.98) to 2227 by 0.90.
- **This is not a bug in the loop + speculation path.** A shift this size from kernel choice alone is normal for
  this quantized stack.

## 2. greedy-1 diverges at token 57 (T=3, stock also differs)

- Off: 269 over 568 by **0.398** (a near tie by stock's standard). Spec: 568 over 269 by 0.901. The shift is 1.30.
- The drift builds over earlier positions with the same tokens: position 54 already shifts by 0.86 (3681 is chosen in
  both runs, with a 0.46 lead over 1192 off and 1.32 spec). It does not jump right after one rejected verify.
  Before 54 the median shift is 0.0005.
- **Evidence against a rollback error:** at T=2, `t2-half-spec` → `t2-half-sabotage` (all 5 drafts rejected every
  step, 19,790 drafts, acceptance 0.0) is **bit-identical in every top-5 logprob at every position, in all 10
  prompts**. That includes the two 6-7K-token prompts past the 512 ring wrap and the 2048-key sparse limit. If a
  rejected row's per-pass KV (virtual layers `64+32(p−1)+(l−11)`), indexer tail or pooled key, or Engram history
  (`hyv4flash_engram.h:398-427`, read through `num_accepted`) leaked, sabotage would move the logprobs. The T=3 path is
  the same code with one more virtual pass (DESIGN.md:68-74).
- **Open:** T=3 has no sabotage case, so the T=3 rollback is shown by construction only, not by a run.

## 3. The refeed misses

- They are **not at the same position in all three cases.** `t2-half-spec` and `t2-half-sabotage` miss at g0-1@1
  (want 13, got 2227; clean margin 0.239, verify-side margin 0.008). That is the token-1 shape flip from section 1,
  seen from the prefill side. The sabotage refeed **is not independent evidence**: its G is bit-identical to spec's,
  and refeed's 1-token cold prefill never verifies, so the result is the same by construction.
  `t3-half-spec` misses at greedy-2@16 (want 11, got 8099; 0.249 / 0.220), a different place.
- **The count rule passes:** 1 miss each, against 1 in controls.
- **The margin rule fails narrowly:** the tie is 0.209, set by **a single sample**, the one controls miss
  (greedy-1@250, `verdict-spec.py:171`). `stock-spec` runs no `rshort`, so stock adds nothing to the short
  calibration. The misses exceed the tie by 0.03-0.04 nats, while stock's own near-tie shifts reach 0.83.
- **The rule is the weak part, not the loop.** Calibrating on n = 1 is not a tie.

## 4. Why ngram fails; acceptance

- **ngram:** the FAIL comes from `arrival5.7K MISSING` and `pf6 MISSING`. The case runs no `glong` (`spec-check.sh:158`;
  the same at TP4, `tp4-gates/scripts/tp4-gates.sh:207`), and `verdict-spec.py:138` counts MISSING as a failure. Its two real flips
  are near ties: g0-4@90 at 0.324 and greedy-2@71 at 0.032. Its refeed is 40/40 and 10/10. This is a driver/verdict
  mismatch in an informational line.
- **Acceptance: the loop's is not half of stock's.** The "0.44 vs 0.2" figure compares different windows (counters
  from `spec-metrics.jsonl`):

  | Case | Whole case | tput1 window | Long leg |
  |---|---|---|---|
  | stock-spec | 2499/5665 = **0.441** | 62/325 = 0.191 | 348/830 = 0.419 |
  | t1-controls-spec | 1869/4195 = 0.446 | 0.191 | — |
  | t2-half-spec | 3058/7355 = **0.416** | 63/320 = 0.197 | 349/815 = 0.428 |
  | t3-half-spec | 3000/7480 = **0.401** | 68/305 = 0.223 | 341/860 = 0.397 |

  Like for like, the loop's acceptance is within about 10% of stock's (0.42/0.40 vs 0.44). Low tput1 acceptance is
  a property of that prompt, which every case shares. **There is no sign of a wrong tap.** DFly2 reads Lkv 25-41,
  all downstream of the core (11-20), so it sees post-loop states, as designed. With a trained adapter acceptance will
  drop somewhat (DESIGN.md:118).

## 5. Verdict and the smallest GPU check

**The gate rule is too strict. No defect found.** The rule (`verdict-spec.py:110,121`) needs the *larger* of both
runs' gaps at a flip to be ≤ min(0.5, max of stock's flip margins). Stock's own calibration pair flips at greedy-1@180
with a 0.604 margin (shift 0.69), so **stock fails its own rule**. The 0.5 cap sits under stock's own p90 shift (0.51).
I did not relax anything. Proposed rules for the PM:
- **(B) greedy:** compare the shift distribution over the shared prefix, not single flips. Loop p90 and p99 stay
  ≤ 1.5× the calibration pair's, and the loop's max stays ≤ the pair's max. TP2 today: T=2 0.44 / 0.91 / 1.61 and
  T=3 0.42 / 0.82 / 1.30 against stock 0.51 / 1.07 / 2.28, so it passes.
- **(B) storms:** make the hard rollback test strict: spec → sabotage **bit-identical in every top-5 logprob**,
  stricter than today's token check. It passes at T=2 today.
- **(B) refeed:** calibrate on stock-spec `rshort` as well, and set the tie to stock's near-tie shift p99, not n = 1.
- **ngram:** add `glong` to its steps, or have the verdict skip prompts a case did not run.

**Smallest GPU check (TP4, HIP 0-3, after the running TP4 gates; about 8-10 minutes, 2 server starts):**
- `t3-half-sabotage` (spec-loop YAML, `PASSES=3 DAMP=0.5 DFLY_SABOTAGE=1`, `gshort glong`), compared bit-for-bit with
  the TP4 `t3-half-spec`. Identical closes T=3 rollback; any logprob difference is a real defect at T=3.
- `stock-spec` with `rshort`, to calibrate the refeed tie.

The TP4 Gate S cases already planned (`tp4-gates/scripts/tp4-gates.sh:193-209`) give the TP4 shift distributions for the same
comparison. **TP4 status at 11:53 AM:** Gate 1 is running (case 4, `t1-controls`). There is no verdict yet, so
nothing is folded in here.
