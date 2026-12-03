# M4 on m350: calibration, collection and Gate 2 (stock Radiance 2.4.1 + keptn r3.2)

The code is `loop_data` in the m4-prep worktree
`/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-24e957fd-edf36a3d4d0f1bea`. It is uncommitted on base `d000202`.
Once the PM commits it, set `WT=` to that checkout. The frozen inputs are in this directory and listed in
`SHA256SUMS`. GPU steps go through one driver, `scripts/m4-gpu.sh`. Results go to `plan/hy4-m2-m3/out/m4-run/`
(override with `RUN=`).

## Engine (what `m4-gpu.sh` starts)

| Item | Value |
|---|---|
| Binary | `/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance`, stock v2.4.1, unmodified |
| Plugin home | `keptn/.home`: keptn r3.2 plus our loop port, commit `8452620`. The script refuses to start at any other HEAD. Gate 1 showed that with the loop off it is bit-identical to pristine r3.2 (`.home-stock`) |
| YAML | `radiance-m350.yaml`, byte-identical to `keptn-port/scripts/tp2-m350-nospec.yaml`. Settings: port 18381, `tp: 2`, no speculation, `kv-cache-dtype: bf16`, kernels `libr4d_hy4flash,libavx,exl3i`, 8 sequences, ctx 32,768, keptn chat template. Never enable i8 KV |
| Environment | `m1-runner/scripts/env.sh` (ROCm core-10.2), `HIP_VISIBLE_DEVICES=0,2`, `RADIANCE_HY4_ENGRAM_EPS=f32`, `OMP_NUM_THREADS=4`. No `RADIANCE_LOOP_*` variable, so this is the T=1 path |
| Card check | torch reports buses `03 09` for HIP 0,2, and the server log names both cards. `gpu_idle` passes, and no other `bin/radiance` is running. `/graph` has no `Hy4 loop:` note |
| Teacher id | `radiance-2.4.1+keptn-r3.2-8452620/m350/c4761bd3df5769e4d0427e643ca96fd1747c82b157da84f7c5da8632d5ccc913/tp2/t1/f32/exl3i` (m350 sha256 from `out/pm/m350-sha256.txt`) |

Each run records the binary, the keptn commit, the `.so` and YAML hashes, the model, the environment and the drive
temperatures in `$RUN/run-<step>.txt`. The script waits whenever a drive reaches 81°C and resumes at 75°C or below.
The server it starts is stopped on exit with one SIGTERM, then it waits. Before starting, the driver checks mounts,
`SHA256SUMS` and the trainer's tokenizer pins.

Start each step only after the PM's GPU lane go, and wrap the whole driver in the lock:

```bash
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
M4=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-prep
RUN=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-run; mkdir -p $RUN
pgrep -fa bin/radiance        # must be empty
```

## (a) Probe calibration at T=1. Run first, before any collection (about 25 min)

```bash
flock -x $LOCK bash $M4/scripts/m4-gpu.sh calibrate 2>&1 | tee -a $RUN/calibrate.log
```

The driver runs these steps in order:
1. Measures 1- and 8-client tok/s (128-token requests, written to `$RUN/tput.txt`).
2. Runs a 100-row tokenizer preflight.
3. Runs the 158-item probe (48 math, 30 code, 80 BBH) greedy at T=1, first with 1 client, then with 8. Settings:
   `--eval`, a 6,144-token context, a uniform 3,072-token cap, seed 12345.
4. Stops the server.
5. On the idle CPU, it compares the two runs (`probe-stability.json`), grades both, and regrades the 1-client run
   (`probe-regrade.txt`; the target is no change).
6. Writes `calibration.json`.

**Reading the result:**
- `probe-stability.json` identical → evaluate at 8 clients. If not, take the 1-client run as the baseline, and
  decide with the PM whether M8 uses 8 clients (the noise is symmetric) or 1.
- `calibration.json` gives:
  - `baseline_raw`;
  - `baseline_reweighted`: the probe strata weighted to the held-out mix (math 50%, BBH 41%, code 9%);
  - per-stratum accuracy and outcomes, with cap hits and unparsed answers;
  - the decision.

**Decision rule** (fixed before the run, in `loop_data/calibrate.py`):
- If the reweighted baseline is **≤ 75%**, keep v1. Collection uses `$M4` as it is.
- If it is **above 75%**, swap every replaceable BBH family that scored **≥ 7/8** on the probe. Replacements (fresh
  procedural instances, known golds, no pretraining exposure):

  | BBH family | Replacement |
  |---|---|
  | boolean_expressions | 12-step modular trace |
  | navigate | 15-turn route |
  | object_counting | weight-triple counting |
  | penguins_in_a_table | precedence deduction |
  | reasoning_about_colored_objects | 18-swap tracking |
  | temporal_sequences | nested bracket completion |

  Saturated families with no replacement (formal_fallacies, geometric_shapes, dyck_languages, word_sorting) are
  listed under `saturated_without_replacement` and stay in the set. `calibration.json` prints the exact command as
  `refreeze_command`. Run it on the CPU under the lock:

  ```bash
  cd <WT>; PY=.venv/bin/python
  flock -x $LOCK <refreeze_command from calibration.json>       # writes out/m4-prep-v2 (sets, pool, SHA256SUMS)
  (cd $M4/../m4-prep-v2 && sha256sum -c SHA256SUMS)
  SETS=$M4/../m4-prep-v2 flock -x $LOCK bash $M4/scripts/m4-gpu.sh calibrate   # re-measure the v2 probe once
  ```

  The refreeze keeps the probe, held-out and half-A sizes and records the dropped ids. It also rebuilds the pilot
  pool against both evaluation generations. That changes the pool hash, which is why calibration comes before
  collection. If the v2 probe is still above 75%, bring the per-family table to the PM; do not swap a second time
  unasked. From here on, every step uses `SETS=$M4/../m4-prep-v2`.

## (b) Collection to ~2,600 kept rows (TP2 HIP 0+2, about 2.5-3.5 h)

```bash
flock -x $LOCK bash $M4/scripts/m4-gpu.sh collect 4 2>&1 | tee -a $RUN/collect.log   # add SETS=... after a swap
```

**What the driver does:**
1. Measures tok/s at 1 and 8 clients.
2. Runs the preflight.
3. Collects in batches of 2,000 train prompts. Settings: 8 clients, temperature 0.9, top-p 1.0, top-k off
   (Tencent's card), 50% direct (`no_think`) and 50% thinking (`high`), 1,800-token cap trimmed so every row fits
   2,048 tokens, seed 20261203.
4. Journals to `$RUN/collection.sqlite3`.
5. After each batch:
   - appends `label start end cumulative_generated_tokens` to `$RUN/timing.tsv`;
   - verifies with the bwrap sandbox for code, then tokenizes with the pinned template;
   - runs `gate2 audit` and writes `batch-NN/SUMMARY.md`.

**When it stops:**
- **exit 0:** 2,600 kept train rows with no flag. This is the Gate 2 stop: 150 steps × 16 rows = 2,400, plus 10%.
- **exit 3:** a stop-rule pause. The server is stopped for review.
- **exit 1:** collector failure, for example 8 consecutive request failures (systemic).
- **otherwise:** the batch limit was reached. Re-run the same command to continue.

The pool order is a salted hash, so every prefix keeps the 40/25/15/20 bucket mix and the 50/50 mode split. Batch 1
is therefore a fair sample of the full mix.

**Stop rule** (`loop_data/gate2.py`; groups compare only when both sides have ≥ 50 attempts):
- a source's drop rate is more than 20 points above the rest of its mode;
- a difficulty, or source × difficulty, drop rate is more than 20 points above its bucket and mode peers;
- truncation is above 15% in any group;
- there is any terminal request error;
- once 2,600 rows are kept: a bucket share is more than 10 points off 40/25/15/20, or the thinking share is more
  than 10 points off 50%.

At 2,000 prompts some code difficulty × mode groups have fewer than 50 attempts. They become testable from about
batch 2, cumulatively. Math has no real difficulty label: source style is a proxy. Watch trace-token percentiles and
truncation by mode in `verify.json` attrition as the easy-skew check.

**On a pause:** read `batch-NN/gate2.json` flags and `SUMMARY.md`, then decide with the PM:
- top up a thin stratum with matched `--source`, `--difficulty` and `--mode`;
- accept the skew with a written reason;
- or stop.

**Resume:** re-running reuses the journal. Completed ids are skipped, unfinished requests are re-sent, and the output
is regenerated atomically. A changed pool, teacher, sampling or tokenizer is refused by the run fingerprint. Start a
new `RUN` for a new run.

**Throughput (measured, replaces the old u3 estimate):**
- Gate 1, stock 2.4.1 + r3.2 on m350 TP2, T=1, one client: **69.4-70.4 tok/s**. T=2 runs at 54.7 and T=3 at 47.2.
- The 8-client aggregate on this engine is not measured yet. The driver measures it first (`$RUN/tput.txt`), and
  batch 1 measures the real mix (`SUMMARY.md` → "Measured throughput").
- Planning figure: the fork's measured 8-client to 1-client ratio (4.3-6.0x on u3) applied to 69.4 gives
  **300-415 tok/s**.
- About 4,700-5,200 attempts (≈ 0.5-0.55 row yield) × ~750 generated tokens ≈ 3.5-3.9M tokens → **2.4-3.6 h**,
  plus about 1 min to load and about 5-10 min of verification per batch. The summary prints kept rows per hour and
  the time to 2,600 at the measured rate. Replace this planning figure with that number after batch 1.

## (c) Gate 2 evidence

The driver writes the summary after every batch. To regenerate it by hand (CPU only):

```bash
cd <WT>; B=$RUN/batch-NN
.venv/bin/python -m loop_data.gate2 summary $RUN/raw.jsonl $B/verified.jsonl $B/shards \
    --verify-report $B/verify.json --timing $RUN/timing.tsv > $B/SUMMARY.md
```

`SUMMARY.md` contains:
- kept, attempted, drop and truncation totals, the 2,600 target, and the pause flags;
- the kept mix by bucket × mode against 40/25/15/20 and 50/50;
- drop and truncation rates for every mode, bucket, source and difficulty group;
- verification outcome counts;
- measured tok/s per batch, overall rows per hour and time remaining;
- one sample per bucket × mode with prompt, trace and answer clipped to 600 characters (code samples show their test
  count);
- two truncated examples.

**Also show the owner:**
- `batch-NN/shards/manifest.json`: m350 fingerprint, 2,048 width;
- `preflight-collect.json`: tokenizer parity;
- `$RUN/tput.txt` and `run-collect.txt`;
- `SHA256SUMS`;
- any top-up decision.

**Gate 2 passes when:**
- there are ≥ 2,600 kept train rows;
- no flag is left unresolved;
- the shards contain no evaluation id (the verifier refuses evaluation rows);
- the owner gives a go.

Only `train` rows go to the trainer.

## M8/M10 quality scoring (after an adapter exists)

Use the same `eval_collect` settings as calibration:
- greedy, seed 12345, `--eval` (6,144 context), `--max-tokens 3072`;
- the concurrency chosen in (a), the same for both arms;
- a distinct teacher tag and journal per adapter, pass count and damping.

Loop runs use the keptn loop YAML (`keptn-port/scripts/tp2-m350-nospec-loop.yaml`, `hy4loop` in the kernels line)
with `RADIANCE_LOOP_PASSES` / `_DAMP`. Their tag is the teacher id with `t1` replaced by the pass count and damping,
for example `.../tp2/t2-d0.5/...`.

**Staging:**
1. **M8:** fixed half A (`m8-half-a.jsonl`, 2,799 items) at T=1, T=2 and T=3. This is the go/flat call and the one
   retry choice.
2. **M10:** the full held-out set (5,599 items) once, with one pre-registered primary test: T=2 vs T=1, all items.
   T=3 is secondary. Report half B alone (`paired --exclude m8-half-a.jsonl`) as a sensitivity check. T=1 is
   bit-identical to stock, so its run is reused.

**Grading:**
- Grade after the server is stopped, sequentially. Code checks use a 2 s CPU limit and a 6 s wall limit.
- Regrade the baseline and `cmp`; the target is no change.
- Both arms must carry the same `scorer_sha256`; `paired` refuses otherwise.

**The paired report gives:**
- exact two-sided McNemar, the paired gain and a 95% interval;
- cap hits per arm and the result on jointly uncapped items.

Unparsed answers are a separate outcome: sample them by arm. In the primary result, caps and unparsed answers count
as wrong.

```bash
cd <WT>; PY=.venv/bin/python
$PY -m loop_data.evaluation score $SETS/heldout.jsonl $RUN/heldout-t2.raw.jsonl $RUN/heldout-t2.graded.jsonl
$PY -m loop_data.evaluation paired $RUN/heldout-base.graded.jsonl $RUN/heldout-t2.graded.jsonl
$PY -m loop_data.evaluation paired $RUN/heldout-base.graded.jsonl $RUN/heldout-t2.graded.jsonl --exclude $SETS/m8-half-a.jsonl
```

**Power** (+2 points, two-sided α = 0.05, paired; n80 = 1,960 / 2,941 / 4,903 at discordance q = 0.10 / 0.15 / 0.25):
- Half A (2,799) has about 92% / 78% / 56% power.
- The full set (5,599) has about 99.7% / 97% / 85%.
- M2 measured q = 5-11% at a 91% baseline. Expect 0.10-0.20 for a trained adapter on a harder set.

Shared templates and pretraining exposure limit how far these nominal numbers generalize.

**GPU time at 8 clients, about 400 tokens per item:**

| | T=1 | T=2 | T=3 |
|---|---|---|---|
| Half A | ≈ 0.8-1.1 h | ≈ 1.0-1.4 h | ≈ 1.2-1.6 h |
| Full set | about twice half A | | |

Re-estimate from the calibration tok/s and item lengths.
