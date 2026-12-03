# M4 desk preparation: round 2, re-pointed at stock Radiance 2.4.1 + keptn r3.2

m4-prep, 2026-12-03. Desk and light CPU only. The code is uncommitted in worktree
`t3-24e957fd-edf36a3d4d0f1bea` (branch `t3/m4-prep-implementation`, base `d000202`). It consists of `loop_data/` (new:
`evaluation.py`, `eval_answers.py`, `gate2.py`, `refreeze.py`, `calibrate.py`, `tests/test_m350_pilot.py`) and
changes to `pool.py`, `collect.py`, `verify.py`, `__main__.py` and `tests/test_pipeline.py`. **Tests:** 57 pass in
3 s on CPU, with none deselected (`tests.log`). The GPU steps are in `RUNBOOK.md` and `scripts/m4-gpu.sh`.

## Review findings: status

| Finding | Status |
|---|---|
| **B1** pool order | Fixed. The pool is emitted in salted-hash order (`hy4-m4-pool-order-v2:`). Every prefix keeps the mix (see the prefix check below), and a test asserts it |
| **B2** format-blind scorer | Fixed (`eval_answers.py`). It strips markdown emphasis, accepts MC letters with or without parentheses and option text, compares dyck answers without spaces and word lists without commas, and strips math `\text{}`, units, `^\circ`, `\$`, `x =`, `\frac12`, `\tfrac` and `[12]`. `unparsed` is an outcome separate from `wrong`. Every row of the review's table is a unit test. `scorer_sha256` is in each graded row, and `paired` refuses mixed scorers |
| **S1** baseline headroom | Calibration runs first. A fixed rule (`calibrate.py`) reweights the probe to the held-out strata. Above 75%, it names the exact BBH families to swap (≥ 7/8 on the probe) and prints the `refreeze` command (six procedural replacement families) |
| **S2** code checks | 155 multi-answer or tolerance items and 9 float-output items are dropped. Grading runs after the server stops, with a 2 s CPU limit and a 6 s wall limit, then a regrade with `cmp` |
| **S3** bad golds | Solutions with more than one distinct box, and "all solutions" prompts, are dropped (141 items, including the five known: test/333, 414, 2656, 4060, 4559) |
| **S4** code boilerplate | The overlap check runs on the statement with Input/Output/Constraints/Examples stripped. Code drops for evaluation overlap fall from 963 to 94 (math: 151). Real duplicates are still caught (test) |
| **S5** target | Gate 2 stops at **2,600 kept train rows** (150 × 16 + 10%). Active tokens are information only |
| **S6** eval cap | `--eval` uses a 6,144 context and a uniform 3,072 cap (the collector refuses a prompt that would shrink it). Every frozen prompt fits. The paired report gives cap hits per arm and the result on jointly uncapped items |
| **S7** clients | The calibration runs the probe at 1 and 8 clients and compares the texts (`stability`) |
| **N1-N4** | N1: ROCm core-10.2 is now correct (stock 2.4.1 build). N2: the full test run is recorded. N3: the power table uses q = 0.10-0.25. N4: the trace-length and truncation-by-mode audit is the easy-skew check |

## Frozen sets (rebuilt once; hashes in `SHA256SUMS` and the manifests)

| Set | Math (MATH L3-5) | Code (TACO) | Reasoning (BBH ×10) | Total |
|---|---:|---:|---:|---:|
| Held-out (M10) | 2,805 | 478 | 2,316 | **5,599** |
| Half A (M8, salted) | 1,402 | 239 | 1,158 | **2,799** |
| Calibration probe | 48 | 30 | 80 | **158** |

- **Exclusions:** M2 probe ids, BetterBench (both corpus versions) and the pool, using exact, 13-gram and URL checks.
  Every exclusion is listed in `evaluation-drops.jsonl`.
- **Power** (+2 points, paired, α = 0.05) at discordance q = 0.10 / 0.15 / 0.25:
  - half A: 92% / 78% / 56%;
  - full set: 99.7% / 97% / 85%.
- **Expected baseline:** about 77-87% (review S1). Calibration measures it before anything else.

**Pilot pool** (`pilot-pool.jsonl`):

| | Rows | Detail |
|---|---:|---|
| Train | 12,322 | math 4,929 (40%), code 3,081 (25%), science 1,848 (15%), chat 2,464 (20%); 6,161 direct and 6,161 thinking |
| NLL held-out | 862 | |
| Internal probe | 208 | |

At about 0.55 row yield, the train split is about 2.6x the 4,700-5,200 attempts that 2,600 kept rows need.

**Offline check** (`scripts/offline-check.py`, exit 0, results in `offline-checks.json`):
- **Hashes:** every set matches its manifest and the drop log.
- **Overlap:** half A ⊂ held-out; held-out ∩ probe = ∅; no M2 id.
- **Golds:** math golds agree with a fresh rebuild; the five known-bad golds are in the drop log.
- **Prompt length:** every eval prompt fits the 6,144 context with the 3,072 cap (longest prompt 1,530 tokens).
- **1,396 procedural v2 items:** generated, checked, and scored correct against their own golds.
- **Pool vs evaluation:** every pool row passes the exact, 13-gram and URL checks against M2, BetterBench, held-out
  and probe.
- **Pool prefixes:** at 500, 2,000 and 4,000 rows, every prefix stays within **2.0 points** of the full mix by
  source, difficulty, bucket and mode.

**Round-3 fix found by this check:** the round-2 pool was still about **11 points short on code** in every prefix.
`balance_pilot` filled each bucket's quota in the same salted order the pool is emitted in. The abundant buckets
filled early, so the scarce code rows piled up in the tail (1,593 of the last 2,322 rows). Selection now uses its
own salt (`hy4-m4-pool-select-v3:`), and a regression test covers it (it fails with one shared salt). The pool was
rebuilt with the same counts.
- `pool_sha256 1a740ea5…`
- `scorer_sha256 0d41acda…`

Nothing has been graded yet, so the scorer hash change costs nothing.

## Engine re-point (task 2)

- **YAML:** `radiance-m350.yaml` is now byte-identical to `keptn-port/scripts/tp2-m350-nospec.yaml` (sha256
  `9fb1e0c7…`). Settings: port 18381, TP2, no speculation, bf16 KV, `exl3i`, 8 sequences, keptn chat template.
- **Runbook and driver:**
  - stock binary, `keptn/.home` (refuses any HEAD other than `8452620`), core-10.2 `env.sh`;
  - `HIP_VISIBLE_DEVICES=0,2` with a torch bus check (`03 09`) and a server-log check;
  - no loop variable, with `/graph` confirming no loop note.
- **Teacher id:** `radiance-2.4.1+keptn-r3.2-8452620/m350/c4761bd3…c913/tp2/t1/f32/exl3i`.
- Nothing delivered references the retired fork except as history.

## GPU work left for the PM (RUNBOOK)

1. **(a) Calibration** (about 25 min):
   - 1- and 8-client tok/s, preflight;
   - the probe at T=1 with 1 and 8 clients;
   - after the server stops: stability check, grading and regrade, and `calibration.json` with the decision and the
     exact refreeze command. If a swap is made, re-measure the v2 probe once.
2. **(b) Collection:** 2,000-prompt batches on TP2 HIP 0+2 until 2,600 kept rows or a stop-rule pause. After every
   batch, the driver measures tok/s and time to target.
   - **Measured so far:** 69.4 tok/s at 1 client, T=1 (Gate 1).
   - **Planning figure:** 300-415 tok/s at 8 clients, which gives **2.4-3.6 h**. Batch 1 replaces it.
3. **(c) Gate 2 summary:** `gate2 summary` writes `batch-NN/SUMMARY.md` with counts, kept mix, drop and truncation
   rates, verification outcomes, throughput and ETA, and samples per bucket × mode.

`V2-SWAP.md` keeps the optional curated-item route (recent contest items). It is not needed for the procedural swap.
