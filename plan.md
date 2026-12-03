# Hy4-flash loop adapter: critical path (M0-M10)

Regenerated 2026-12-03, 10:30 AM CT; status updated 11:30 AM CT. Organised by milestone; each milestone has its gate, status and next actions.
How we got here is in "History" at the end. Times and costs are estimates until measured.

**Goal (owner, 2026-12-02):** learn the training stack; a quality gain on Hy4 is the bonus.
**Quality bar:** a clear paired gain (about +2 points on held-out reasoning/math/code, T=2 vs T=1) and no
BetterBench regression.
**Budget:** up to $350 of rented GPU, staged; $50 per run, $100 for the pilot stage. Every rental needs the owner's OK.

## The stack (fixed)

| Part | Choice | Pin |
|---|---|---|
| Base model (trained on and served) | keptn's EXL3-V3 **m350** (`keptn/hy4-flash-exl3`) | revision `39c05295`; sha256 `c4761bd3…c913` (verified 2026-12-03) |
| Serving engine | unmodified **stock Radiance v2.4.1** + **keptn's plugin** `codeberg.org/keptn42/radiance-exl3-oot` | tag `exl3-2.4.1-r3.2`; our loop on local branch `hy4-loop/port-r3.2`, commit `8452620` (never pushed) |
| Loop | layers 11-20 of 42 repeated T times, coda LoRA on 21-28, `engram_rule: anchor` | confirmed twice (M2) |
| Trainer | port of `jasontitus/loopedqwen-next` (alesha-pro's recipe); m350 base decoded bit-exact (CPU and Triton) | `main` + branches below |
| Pilot hardware | one MI300X 192 GB on **AMD Developer Cloud** (DigitalOcean-run; **$1.99/h** on-demand, 720 GB boot + 5 TB scratch, seen 2026-12-03); DigitalOcean direct $2.59/h fallback | pilot = steps 1-150 of the 1,200-step run |
| Agents | Claude Opus 5.5 (high) for everything; no Codex (owner, 2026-12-03) | |
| Local GPUs | HIP 0 + HIP 2 (the x8 cards; owner's GPU1 + GPU3) for TP1/TP2; all four for TP4; never HIP 4 | |
| Serving flags | `exl3i` kernels, `RADIANCE_HY4_ENGRAM_EPS=f32`, KV bf16 (the loop is untested with i8 KV) | |

**Machine rule:** one heavy or GPU job at a time under the shared lane lock
(`flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`). GPU work
needs no per-step approval (owner's standing go); rentals, sign-ups and spending always do.

## The gates in one table

A gate is a check that must pass before the next stage starts. Machine gates are tests with a pass/fail rule; owner
gates are Adam reading a one-page summary and saying go. Baseline 1 is a stopping point for planning, not a gate.

| Gate | Plain question | Checked by | Unlocks | Status |
|---|---|---|---|---|
| **Gate 1** | Does our loop code leave the model unchanged when it is off, and behave exactly as designed when on? (bit-for-bit) | machine, GPU | all GPU work with the loop | **Passed at TP2** (9:38 AM) **and TP4** (12:13 PM) |
| **Gate S** | With speculative decoding on, is the loop exact? Rule v2 (Adam, 2026-12-03): good guesses vs all-wrong guesses bit-identical at T=2 and T=3 (rollback exact), and spec on/off drift no worse than stock's +10% | machine, GPU | cloud work (required before Gate 3) | **TP2 passed** (rule v2, 12:25 PM); TP4: rollback exact, drift re-run (40 prompts) pending |
| **M3 exit** | Does the trainer's copy of the model compute what the serving engine computes, layer by layer, and does a T=3 training step fit one card? | machine, GPU | training on the cloud | T=3 step **passed**; layer parity: layers 0-1 under check (limit looks too strict) |
| **Gate 2** | Is the pilot training data right? (row counts, drop rates, samples, held-out baseline) | **Adam** | renting for the pilot | after collection (~4:30 PM) and the planning session |
| **Gate 3** | Is everything ready to rent? (Gates 1, S, M3 exit, 2, the difficulty-screened held-out set, a $0.05 cloud rehearsal, cleanup, $0 spent) | **Adam**, go/no-go | the pilot rental (M6, $50 cap) | not yet; AMD credit ~Dec 8 |
| **Gate 4** | Pilot measured: does the full run project under $350, and which training data for it? | **Adam** | the full run (M8) | after M6 |
| M9 approval | Is the optional reinforcement stage worth the money? | **Adam** | M9 | only if M8 shows promise |

## Status at a glance

| M | Milestone | Gate | Status (2026-12-03, 11:30 AM CT) |
|---|---|---|---|
| M0 | Desk prep | — | **Done** (2026-12-02) |
| M1 | Hy4 serves here with the loop (+ speculation) | Gate 1, Gate S | **Gate 1 passed** on stock + keptn r3.2 (9:38 AM); speculation with the loop being built (Gate S) |
| M2 | Untrained loop test | — | **Done**; re-checked on the new engine (keep 11-20) |
| M3 | First real training + m350 trainer base | M3 exit | **Mostly done**: OOM fixed; T=3 step passes on one card; layers 0-1 parity limit under check |
| M4 | Pilot data + held-out set | Gate 2 | **Running**: held-out v3 done (74.1%, under the 75% ceiling); collection at TP4 (881 tok/s) after Baseline 1 |
| M5 | Cloud ready + cleanup | Gate 3 | **Running (owner steps)**: AMD Developer Cloud account made, $100 credit requested 2026-12-03 (answer ~Dec 8); cleanup deferred |
| M6 | Hy4 pilot (rented) | Gate 4 | — |
| M7 | Serve the trained adapter | — | Desk can start now (not started) |
| M8 | Full training run (rented) | — | — |
| M9 | Reinforcement stage (optional) | own approval | — |
| M10 | Verdict and wrap-up | — | — |

**T=3 dropped before cloud (Adam, 2026-12-03 ~1:00 PM):** "satisfied with the T=3 demonstration; drop all T=3 before
cloud runs." T=3 works (Gate 1 deterministic, rollback bit-exact at TP2 and TP4, one-card train step fits) and stays as
evidence; from here every gate, training run and evaluation uses **T=2** (and T=1 as the baseline). Gate S: T=2 rules
only. Pilot and full run train at T=2 only; evaluation at T=1/2.

**TP rule (Adam, 2026-12-03):** development and tests favor TP4 (HIP 0-3) for speed; every correctness gate covers
TP2 and TP4 (TP1 where the cloud shape needs it).

**Order from here:** M3 parity + train check and M4 calibration/collection share the GPUs one job at a time → Gate 2
→ Gate S (M1) → M5 + cleanup → Gate 3 → M6 → Gate 4 → M7 → M8 → M10 (M9 optional). Desk work (M1 speculation, M7)
runs alongside. Calendar if nothing goes wrong: Gate 2 and Gate S in 1-2 days; M5 when the owner does the account
steps; M6 one day; M7-M8 one to two weeks; M10 a week.

## Baseline 1 (target ~3:00 PM CT, 2026-12-03): finish what is in flight, start nothing new, then stop and plan

Moved from 3:30 PM after the Hypervisor audit: the full serial GPU queue (with collection) ends ~4:30-5:30 PM, so
**collection is cut from Baseline 1** and runs unattended after it (GPU-only, ~2.5-3 h; Gate 2 is the first item
after planning). GPU order, one job at a time under the lock:

| # | Job | Needs | Est. CT |
|---|---|---|---|
| 1 | Probe calibration | — | **done**: v2 78.2% → Adam dropped math Level 3 → **v3 74.1%** (offline, no GPU; probe 142, half 2,354, full 4,708); collect with `SETS=out/m4-prep-v3` |
| 2 | TP4/TP2 speed test | — | **done 11:21**: TP4 16 clients 881 tok/s vs TP2 8 clients 374 → collect at TP4 |
| 3 | Gate S (speculation on vs off, 16 server starts) | — | **running** since 11:24 (case 5 of 16 at 11:29), ends ~12:15 PM |
| 4 | M3 parity + T=3 train check | — | OOM fix reviewed + committed `f6ee293` (pushed); (d) long, (e) T=3 pass; (d) short layers 0-1: limit 2^-7 is 13-50x tighter than keptn's own bound, no sign of a real mismatch → parity-iso (Opus) adds an isolation check, then ~10 min GPU |
| 5 | TP4 Gate 1 + Gate S (Adam: real-world use is TP2 and TP4) | tp4-gates (Opus) drivers | ~12:30-1:15 PM |
| 6 | Merges to `main`, Baseline 1 report | — | ~1:15-3:00 PM |
| — | Collection at TP4, after Baseline 1 (Adam) | — | ~3:00-4:30 PM |

If a fix lands late, its GPU job slides after the one that is ready; if neither fix is ready by noon, collection
starts at noon instead and Baseline 1 stays ~3:00 PM with Gate S/parity reported as open.
Planning session first covers (Adam, 11:25 AM): Gate 2 + collection review, M5 cleanup, local m350 training steps.
Still deferred: M7 desk work, M8 data options, drafter retuning, new research. Deliverable: a one-page Baseline 1 report (what passed, numbers, what's open).

## Where plan state lives

`plan.md` (this file, git) is the source of truth. `plan/` holds briefs, `plan.json`/`plan.html`, reports and
verdicts, committed as small text only (`plan/.gitignore`; logs, captures and data stay out). The PM owns every
commit. **Remote and backup:** GitHub `origin` = https://github.com/adamczhang/Loopy-Hy4 (public; Adam accepted
that the plan, briefs and cloud scripts are public), replacing the BIG1 copy; the hypervisor no longer makes backups.
The PM pushes `main` right after every commit to it, and an agent's branch once reviewed; work-in-progress branches
stay local. Before each push: no secrets, no large data (`plan/.gitignore`); never force-push. keptn stays local
(its branches are pushed nowhere). Adam, 2026-12-03.

## M0. Desk prep — done

Report, trainer port, data scripts, plugin path A, cloud scripts; reviewed and merged (2026-12-02).

## M1. Hy4 serves here with the loop — Gate 1 passed; speculation in progress

**Done (Gate 1, 2026-12-03 9:38 AM):** the loop ported onto keptn's r3.2 (`8452620`, reviewed: 0 blockers), built
against stock 2.4.1. On m350 at TP2 (HIP 0+2): loop off = untouched keptn plugin and controls-T=1 = T=2 λ=0, bit for
bit; deterministic at λ=0.5/1 and T=3; R3 refeed 39/39 and 40/40. Speed (1 client): 69.4 tok/s T=1, 54.7 T=2, 47.2
T=3 (Code000's fork: 55.9 / 43.9). Evidence: `plan/hy4-m2-m3/out/keptn-port/gate1/verdict.txt`.

**M1b. Speculative decoding with the loop (owner requirement before any cloud work).** The port refuses speculation
as a guard: the DFly2 drafter isn't wired into the loop graph, and rolling back per-pass KV and indexer state after
rejected guesses is untested. loop-spec (Opus) is designing and building it on keptn branch `hy4-loop/spec`; it
stops and reports if stock Radiance would need edits.
- **Gate S:** greedy spec-on = spec-off bit for bit at T=1 (stock and port), controls-T=1, T=2, T=3; acceptance rate
  and tok/s per setup (reference: keptn's m350 with speculation ~107 tok/s). Must pass before Gate 3.
- Also: refuse or test the loop with i8 KV (review S3) before any i8 use.
- If acceptance drops a lot once the adapter is trained: drafter retuning (local, after M8) is the fix.

## M2. Untrained loop test — done

On the new engine (80-item probe, 2026-12-03): baseline 73/80 (both runs, same as the fork); 11-20 at T=2 λ=1 73,
λ=0.5 74, T=3 λ=0.5 74; p = 1.0 everywhere. **Keep layers 11-20.** The untrained loop is harmless but gives nothing;
the probe set is too easy (91%) to show a gain, so M4's held-out set is built with headroom.

## M3. First real training and the m350 trainer base — exit gate pending

Done:
- ROCm PyTorch venv (`trainer/.venv`, torch rocm10.2).
- Qwen2.5-0.5B smoke train on HIP 2: CE 0.166 → 0.082 in 400 steps; kill/resume exact; export round trip exact;
  T∈{2,3}; 0.56 / 0.72 s per step.
- m350 base in the trainer: CPU decoders bit-exact vs keptn's `exl3i_decode.c` (merged `d000202`); Triton decode
  bit-exact vs CPU on HIP 0; decode-dump tool linked to stock + keptn; m350 layer 11 forward/backward runs (CPU decode
  is 95% of the time → the Triton decoder is required).
- Four TP2 activation captures from stock + keptn (no engine change needed).

Remaining:
1. **Layer-wise parity** (trainer vs engine, one layer at a time, negative controls must fail): blocked on an
   out-of-memory bug (every layer's experts staged at once); parity-fix (Opus) fixing.
2. **T=3 train check** on one card, then **a few real training steps on m350 locally** (does loss fall on Hy4's own
   data?), ~1-2 GPU h.
3. Merge the Triton/parity branch (`3cf3d79`) to `main` after the GPU checks pass.

**Exit:** parity passes against stock + keptn with the negative controls failing; the T=3 train step fits one card;
loss falls on m350; decode time per layer visit measured (target 5-7 ms). M3b (Moonlight) skipped.

## M4. Pilot data and the held-out test set — running → Gate 2

Done (branch `23c4cb0`, 57/57 CPU tests): prompt pool of 12,322 training prompts (40% math OpenMathInstruct-2, 25% code
TACO/APPS, 15% science QASC, 20% chat UltraChat; half thinking, half direct; every prefix within 2 points of the mix);
held-out staged (158-item probe → fixed half 2,799 for M8 → full 5,599 once for M10), decontaminated against the pool,
M2's probes and BetterBench; driver `out/m4-prep/scripts/m4-gpu.sh` on stock + keptn.

Remaining:
1. **Probe calibration** on m350 at T=1 (running): if the baseline is above 75%, swap saturated families, re-freeze.
   Measured: 60.9 tok/s at 1 client, 366.5 tok/s at 8 clients.
2. **Collect ~2,600 kept rows** (~2.5-3 h at TP2, less if the TP4 test wins); drop-rate stop rule by source and
   difficulty. **Without speculation** (decided 2026-12-03): collection runs 8-16 requests at once, where speculation
   adds little, and Gate S is not yet run; rows are greedy T=1 text, so the teacher output does not depend on it.
3. Merge `23c4cb0` to `main`.
4. **Difficulty-screened held-out set (owner requirement, 2026-12-03: required before any cloud use).** Every
   held-out question must sit in the useful range: the base model solves it sometimes, not always or never. Sample the
   base m350 at T=1 k times per candidate (k=4 first pass; 4 more on the survivors), keep those solved 1-7 of 8.
   Candidates: the 4,708 v3 held-out questions plus fresh ones from sources **disjoint from the pilot pool** (so the
   collected training rows stay clean). Cost at TP4 (881 tok/s, 828 tokens mean answer): ~1 GPU h per 1,000
   candidates at k=4 → about 5-10 h, overnight, local (no cloud spend). Evaluation on it moves to pass rate over k
   samples, paired by question. Design (Opus) in the planning session; the run fits before the AMD credit (~Dec 8).

**Gate 2 (owner):** counts, drop rates, samples, probe baseline; the owner says it looks right.

## M5. Cloud ready + cleanup → Gate 3

1. Owner (~15 min): AMD Developer Cloud account (**created 2026-12-03**), the introductory credit request (text in
   `plan/hy4-m2-m3/out/cloud-credits/amd-credit-application.md`; activate the credit only at Gate 3: it expires 30 days
   after activation), the GPU limit-increase request ("Request Access"), a payment method, and two API tokens (run +
   delete-only) into secure cards.
2. Agents: read-only token test, delete-permission check, persistent watchdog, budget ledger in `state/`. The pilot
   downloads m350 from Hugging Face at the pinned revision (no upload).
3. Rehearsal on the cheapest droplet (~$0.05): launch, watchdog, kill switch, teardown, nothing left billing.
   AMD credit facts (credits research, 2026-12-03, `plan/hy4-m2-m3/out/cloud-credits/REPORT.md`): $100, MI300X only
   (not storage); a powered-off droplet still bills, so teardown always **destroys**; the card on file is charged
   automatically once the credit is used up, so the ledger and watchdog stop rules still apply; approval 2-3 business
   days; after the pilot, request AMD's "additional credits" for M8.
4. **Cleanup after the engine move** (Opus, desk; starts once M3 and M4 are merged): archive `plan/hy4-serve-g0` and
   finished parts of `plan/hy4-m2-m3`; drop superseded briefs; sweep docs, configs and scripts for the fork, `de153052`,
   u3 and Codex; remove dead worktrees and branches; update vault notes and memory. **Deletes need the owner's OK on a
   list first:** `engine/` (fork clone, 4.9 GB), the u3 container on SERVE (+ model library), stale outputs and caches.
   **GitHub holds just the project (Adam, 2026-12-03; after Baseline 1):** (a) remove `plugin/` (keptn r3.1 + path-A
   loop, superseded by the r3.2 port) in a normal commit, after confirming nothing references it; (b) remove code
   snapshots copied into review folders (`plan/archive/*/out/*/src` and similar code copies under `plan/*/out`), keeping
   reports and verdicts; (c) add `loop/`: our loop as a patch against keptn tag `exl3-2.4.1-r3.2` (from
   `hy4-loop/port-r3.2` plus the speculation commit) with a README to apply and build it against stock Radiance 2.4.1;
   keptn's own code stays off GitHub; (d) keep `trainer/`, `loop_data/`, `cloud/`, `context/`, `plan.md` and plan
   records. History stays; no rewrite or force-push.

**Gate 3 (owner, go/no-go):** one page — Gate 1, Gate S, M3 exit, Gate 2, difficulty-screened held-out set (M4 step 4),
rehearsal clean, cleanup done, ledger at $0.
The owner approves the pilot rental.

## M6. Hy4 pilot (rented, $26-40, cap $50) → Gate 4

1. Launch one MI300X **on-demand** with the Quick Start **PyTorch 2.15.0 on ROCm 10.2** image (same stack as our local
   trainer venv); download m350 at `39c05295`, check sha256; build the prelude cache. Spot droplets: consider for M8
   only (checkpoints every 25 steps; check the spot price and whether the AMD credit covers spot).
2. Pre-flight (first hour): memory (~128 GB est. at a 16k microbatch), one-row parity against the M3 captures, T=2
   check, decode under 10% of step time, tokens/s. Any failure tears down.
3. Steps 1-150; checkpoint every 25; results home every 30 min; stop rules (<200 tok/s, not training in 3 h, $50 per
   run, $100 for the pilot stage).
4. Export the adapter; tear down; verify nothing is left billing.

**Gate 4 (owner):** measured seconds per step → projected cost of steps 150-1,200; continue only if the whole job
projects under $350. Also decide M8's data options (below). Expected quality at step 150: about neutral.

## M7. Serve the trained adapter — desk now, GPU after M6

1. Desk (Opus, 3-5 agent-days): path B on our keptn branch — load the adapter file, entry gate, mixers, per-pass
   LoRAs, coda; with speculation (M1b); tests against the trainer's reference math with a synthetic adapter.
2. GPU: T=1 exact with the adapter loaded; T=2 run; speed at TP2 and TP4 with and without speculation.
3. Paired test of the pilot adapter on the held-out probe (expect no clear gain yet).

## M8. Full training run (rented, $50-200)

The pilot ran steps 1-150 of 1,200; M8 resumes from its checkpoint to step 1,200. First real quality signal.
1. **More data, local:** top up to ~15M unique tokens (~10 h GPU overnight, same engine and correctness filter).
   Options decided at Gate 4: keep prompts the model solves only sometimes (2-4× collection time; likely the bigger
   win); a 15-20% generated logic/puzzle slice (e.g. `reasoning-gym`) whose families are disjoint from the held-out
   BBH families.
2. **Training, rented:** steps 150-1,200 in one or more rentals; each rental approved by the owner.
3. **Evaluate locally (needs M7):** the fixed held-out half at T=1/2 (~2-3 GPU h), paired; BetterBench at
   T=2 for regressions.
4. **If flat:** one retry within the $350 (first widen the core; then learning rate or ranks); then record the result.

## M9. Reinforcement stage — optional, own approval

Port `train_fp8_rlvr.py` (Opus, 2-4 agent-days); ~200 rented steps rewarding verified answers; evaluate as in M8.
Only if M8 shows promise and the budget allows.

## M10. Verdict and wrap-up

1. Full held-out set (5,599, once) and BetterBench; decide whether to serve the looped model day to day.
2. Durability: the hunk list of our edits to keptn's plugin (`// hy4-loop` markers) and a script that re-applies and
   re-checks them on keptn's next release (or mainline Radiance once Hy4 lands there).
3. Plain-language explainer; archive the plans; offer what to keep running.

## Decisions

- 2026-12-02: learn the stack first; clear paired gain as the bar; up to $350 staged; DigitalOcean MI300X; AMD credit
  application planned (not submitted until the owner says go).
- 2026-12-03: train on the served quant; base model **m350** (replaces u3); engine **stock Radiance + keptn r3.2**
  (replaces Code000's fork); **Opus for all agents**; standing GPU go; HIP 0+2 for TP1/TP2; **speculative decoding with
  the loop required before cloud work** (Gate S); no fork re-run for comparisons (use its recorded numbers).
- M2 short; M3b Moonlight skipped; M5 real rehearsal; no u3 backup; don't contact alesha-pro or Jason Titus for now.
- Held-out staged (probe → half → full); Gate 2 target ~2,600 kept rows; parity is a local M3 gate; batched expert
  decode before M6.
- Open: M8 data options (Gate 4); a local recipe check on a mid-size Qwen (offered, not scheduled); a local 150-step
  run on 3-4 R9700s (possible, slow; not recommended over the pilot).

## Main risks and fallbacks

| Risk | Where it shows | Fallback |
|---|---|---|
| Looping does not help Hy4 (estimate: ~1 in 3 chance of clearing +2 points) | M8 | One retry, then record the null result; the stack is learned either way |
| Speculation with the loop is hard or slow (rollback, drafter input, verify cost) | M1b | Design first; stop before stock Radiance edits; drafter retuning if acceptance drops |
| keptn's plugin changes fast (MoE "heavy development") | Any update | Pinned to r3.2; upgrade only on purpose; re-port with the hunk list; re-run Gate 1 |
| QAT-tuned or EXL3-V4 m-series appears | Later | New weights = retrain; V3 keeps working (keptn, 2026-12-03) |
| Trainer and engine disagree (int8 activations vs bf16) | M3 parity | Tolerance from the engine's own floor (f16 capture); find the difference before relaxing |
| Host RAM tight at TP2 (~91 of 121 GiB measured) | M1, M4, M7 | Loop buffers on the GPU only; smaller batch |
| Held-out set too easy | M4 | Probe calibration; swap saturated families before collection |
| Data skew (source, difficulty) | M4 | Salted-hash order; stop rule; change the mix before renting |
| m350 decode slow on MI300X | M6 pre-flight | Batched Triton decode (before M6); FP8 fallback path kept |
| Full run projects over $350 | Gate 4 | Owner decides: shorter run, more credit, or stop |

## History (how we got here)

- **M0** (2026-12-02): report, trainer, data scripts, plugin path A, cloud scripts; reviewed; merged.
- **M1 attempt 1:** stock Radiance + keptn r3.1 refused IQR-V4 **u3** (built for EXL3). Owner chose Code000's engine
  fork; loop ported there (`de153052`), Gate 1 passed on u3.
- **Base model → m350:** same size as u3, lower KL, public and pinned upstream, decoder easier; u3 had been purged
  upstream. The fork served m350 (Gate 1 passed; 55.9/43.9 tok/s). **M2** on the fork: keep 11-20.
- **Engine → stock + keptn r3.2** (2026-12-03 morning): with m350 the reason for the fork was gone; keptn confirmed the
  plugin runs on unmodified Radiance. Ported, reviewed, Gate 1 passed again, ~24% faster. Code000's fork (`engine/`) is
  a read-only reference until the M5 cleanup.
- Details: `plan/hy4-serve-g0/` (M1 on the fork; research `out/u3-native`, `out/mseries-*`, `out/inkling`) and
  `plan/hy4-m2-m3/` (M1 redo, M2-M4 work, briefs).
