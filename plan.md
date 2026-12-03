# Hy4-flash loop adapter: critical path

Rewritten 2026-12-03 (afternoon) after the base-model and engine decisions. This is the plan going forward; how we got
here is summarised in "History" at the end. Each milestone is one PM plan (`plan/<name>/`), run with the PM skill.
All times and costs are estimates until measured.

**Goal (owner, 2026-12-02):** learn the training stack; a quality gain on Hy4 is the bonus.
**Quality bar:** a clear paired gain (about +2 points on held-out questions, two passes against one) and no BetterBench
regression.
**Budget:** up to $350 of rented GPU, staged; $50 per run, $100 for the pilot stage. Each rental needs the owner's OK.

## The stack (fixed)

| Part | Choice | Pin |
|---|---|---|
| Base model (trained on and served) | keptn's EXL3-V3 **m350** (`keptn/hy4-flash-exl3`) | revision `39c05295`; SERVE copy sha256 `c4761bd3…c913`, verified 2026-12-03 |
| Serving engine | **unmodified stock Radiance v2.4.1** + **keptn's plugin repo** `codeberg.org/keptn42/radiance-exl3-oot` | tag `exl3-2.4.1-r3.2` (`6e3f284`), cloned to `keptn/`; our loop on local branch `hy4-loop/port-r3.2` |
| Loop | layers 11-20 of 42 repeated T times, coda LoRA on 21-28, `engram_rule: anchor` | confirmed by M2 |
| Trainer | port of `jasontitus/loopedqwen-next` (alesha-pro's recipe), m350 base decoded bit-exact against keptn's `exl3i_decode.c` | `main` |
| Pilot hardware | one MI300X 192 GB on DigitalOcean ($2.59/h) | pilot = steps 1-150 of the 1,200-step run |
| Agents | **Claude Opus 5.5 (high) for everything**, coding included; no Codex (owner, 2026-12-03) | |
| Local GPUs | HIP 0 + HIP 2 (the x8 cards; owner's GPU1 + GPU3) for TP1 and TP2; all four for TP4; never HIP 4 (iGPU) | |
| Serving flags | `exl3i` in the kernels line; `RADIANCE_HY4_ENGRAM_EPS=f32` (matches keptn's numbers and the trainer) | |

**Machine rule:** one heavy or GPU job at a time, under the shared lane lock
(`flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`). GPU work
needs no per-step approval (owner's standing go); rentals, sign-ups and spending always do.

## Where we are (2026-12-03)

| # | Milestone | Status |
|---|---|---|
| M0 | Desk prep | **Done** |
| M1 | Hy4 serves here with the loop, exact at λ=0 | **Redo on the new engine** (passed on Code000's fork; port to stock + keptn r3.2 running) |
| M2 | Untrained loop test | **Done** on the fork (keep 11-20); one short re-check on the new engine |
| M3 | First real training + m350 trainer base | **Half done**: CPU decoders merged; Triton decode + parity harness written (uncommitted); smoke train paused |
| M4 | Pilot data + held-out set | **Desk half done** (uncommitted, review fixes part-way); collection not started |
| M5 | Cloud ready | Not started (owner steps) |
| M6 | Hy4 pilot (rented) | - |
| M7 | Serve the trained adapter | - |
| M8 | Full training run (rented) | - |
| M9 | Reinforcement stage (optional) | - |
| M10 | Verdict and wrap-up | - |

## Next steps, in order

1. **Engine move (M1 redo).** Port the loop onto keptn's r3.2 (running, Opus) → Opus review → build → **Gate 1 on stock
   + r3.2**, m350, TP2 on HIP 0+2: loop off = stock plugin, controls-T=1 = T=2 λ=0 bit for bit, determinism at λ>0
   and T=3. ~1 h GPU. Speed is reported next to the fork's recorded m350 numbers (55.9 / 43.9 tok/s); no fork re-run.
2. **M2 re-check** on the new engine: baseline + 11-20 at λ 0.5 and 1.0 on the M2 probe set. ~40 min GPU.
3. **Resume M3** (Opus): finish the Qwen smoke train (HIP 0 or 2); re-point the Triton/parity work to the new engine
   (Radiance taps and the decode-dump tool from stock Radiance + keptn's `exl3i`), review-fix leftovers, commit; then
   the local GPU steps: Triton bit-exact test → TP2 tap capture → layer-wise parity on one card → local train check.
4. **Resume M4** (Opus): finish the review fixes (pool order, scorer, golds, staged held-out, eval cap), point the
   runbook at the new engine, **calibrate the 158-item probe on m350** (swap saturated families if the baseline is
   above 75%), then **collect ~2,600 kept rows** (~2.6-3.9 GPU h, HIP 0+2) → **Gate 2** (owner).
5. **Speculative decoding with the loop** (owner requirement before any cloud work, 2026-12-03; Opus, desk now,
   GPU check after M3). The loop port currently refuses speculation as a guard (the DFly2 drafter isn't wired into
   the loop graph; verify-step rollback of per-pass KV and indexer state is untested). Implement on keptn branch
   `hy4-loop/spec`: verify rows through T passes, rollback, drafter input; loop off unchanged. **Gate S:** greedy
   spec-on = spec-off bit for bit at T=1 (stock and port), controls-T=1, T=2 and T=3; acceptance rate and tok/s
   measured (keptn's m350 with speculation: ~107 tok/s; ours without: 69 / 55 / 47 at T=1/2/3). Also use speculation
   for M4 collection at T=1 once spec-on = spec-off is shown there.
6. **Cleanup after the move** (Opus, desk; starts once M3 and M4 are committed against the new engine, runs alongside
   the M4 collection, done before Gate 3). Nothing left pointing at the fork, u3 or Codex:
   - **Plans and docs:** archive `plan/hy4-serve-g0` and the finished parts of `plan/hy4-m2-m3` into `plan/archive/`;
     drop or rewrite briefs marked "superseded"; sweep `plan.md`, `trainer/` configs and READMEs, the runbooks and
     scripts for fork paths, `de153052`, u3 and Codex mentions.
   - **Git:** remove merged or dead worktrees and branches (`.worktrees/m1` / `m1-serve`, `t3/implement-m3-decoder`,
     the M3/M4 worktrees once merged); keep `keptn/` on `hy4-loop/port-r3.2` and commit the port there (local only).
   - **Disk (owner approves each delete; a list first):** `engine/` (Code000 fork clone, 4.9 GB) and its build dirs;
     the u3 container in `SERVE/models/hf/keptn/hy4-flash-iqr-v4/` (with the model library updated in the same step);
     stale `out/` artifacts and caches.
   - **Memory:** update the vault notes and this project's memory that still describe the fork or u3 as current.
7. **M5** (owner ~15 min + agents): DigitalOcean account and tokens, AMD credit application, watchdog, ledger, $0.05
   rehearsal → **Gate 3** (owner approves the pilot rental).
8. **M6 pilot** → **Gate 4** → M7 → M8 → M10 (M9 optional).

Steps 2-4 share the GPU lane one job at a time; desk work (including steps 5 and 6) runs alongside. Calendar if nothing goes wrong: steps 1-4
about 2-3 days; M5 as soon as the owner does the account steps; M6 one day; M7-M8 one to two weeks; M10 a week.

## M1. Hy4 serves here, on the final engine

1. Clone keptn's repo at `exl3-2.4.1-r3.2` (done, `keptn/`); build against stock Radiance v2.4.1
   (`/run/media/adam-zhang/LAB/Projects/Radiance`, read-only) into our own Radiance home.
2. Port the loop onto `plugins/hyv4flash_exl3` on branch `hy4-loop/port-r3.2`: path A (written for keptn's r3.1) plus
   every reviewed fix from the fork port (`de153052`): λ=0 runs the repeats, the controls-only switch
   `RADIANCE_LOOP_GRAPH=1`, refusal of speculation and resident KV with the loop on, full setting validation, the reuse
   shared-expert fix, a `// hy4-loop` marker on every hunk. Opus review, build, CPU tests.
3. Gate 1 as in "Next steps" 1, plus the synthetic adapter parse test (for M7).

**Gate 1 (owner):** m350 serves on stock + r3.2 with the loop built in; the λ=0 check is exact.

## M2. Untrained loop test — done; re-check on the new engine

Result on the fork (m350, 80-item probe set): baseline 73/80; looped 72-73/80 at T=2 and T=3, p = 1.0 everywhere, no
degenerate output; λ=0.5 stays closest to baseline; answers get shorter. **Decision: keep layers 11-20** (21-30 not
better by a clear margin). Re-check on stock + r3.2 (step 2 above). Lesson: that probe set is too easy (91%) to show
a gain; M4's held-out set must have headroom.

## M3. First real training and the m350 trainer base

1. ROCm PyTorch venv in `trainer/.venv` (done: torch rocm10.2 wheel; never `expandable_segments`).
2. Qwen2.5-0.5B smoke train on one x8 card: loss falls, checkpoint/resume, export round-trip, T in {2,3}
   (paused at step ~365 with loss falling; finish it).
3. m350 base path in `trainer/` (**done**, merged `d000202`): `.rad` reader; CPU decoders for the trunk (u5 trellis,
   i8 ± FWHT, E4M3 Engram) and EXL3-V3 `mad` experts, bitwise equal to keptn's `exl3i_decode.c` and Radiance's
   encoding code on 46 real-tensor cases; trunk decoded once and resident; sha checked once per file.
4. Triton expert decode (batched, grouped GEMM), the decode-dump tool, the layer-wise parity harness (trainer's own
   router gated against Radiance's; negative controls must fail; sliding window exercised) and a local train check
   (**written and reviewed, uncommitted**; re-point to the new engine, then run on GPU).

**Exit:** the trainer has trained something real; the Triton decode equals the CPU reference bit for bit on hardware;
layer-wise parity against Radiance (stock + keptn r3.2) on m350 passes with negative controls failing; decode time per
layer visit measured (target 5-7 ms). M3b (Moonlight) skipped.

## M4. Pilot data and the held-out test set

1. Held-out set (frozen, staged): a 158-item calibration probe → a fixed half (~2,800 items) for M8's working checks
   (~3-4 GPU h for T=1/2/3) → the full set (~5,565) once, for M10. Reasoning, math and code (knowledge doesn't move
   with passes); format-blind scoring; decontaminated against the pool, M2's probes and BetterBench. Target baseline
   50-70%: if the probe shows >75%, swap saturated families and re-freeze before collection.
2. Prompt pool (~19.5k prompts; OpenMathInstruct-2, TACO/APPS, QASC, UltraChat; code ~25%), salted-hash order so any
   prefix keeps the mix; 50% direct / 50% thinking; Tencent's recommended sampling; 2,048-token rows.
3. Collect on Radiance m350 (stock + r3.2, TP2 on HIP 0+2) until **~2,600 kept rows** (150 steps × 16 rows + margin),
   ~2.6-3.9 GPU h; drop-rate stop rule by source and difficulty.

**Gate 2 (owner):** counts, drop rates and samples; the owner says it looks right.

## M5. Cloud ready — owner steps can start any time

1. Owner (~15 min): DigitalOcean account, card, $50 prepayment, two tokens (run + delete-only) into secure cards; the
   AMD credit application (text in `plan/archive/hy4-loop-build/out/cloud-ops/amd-credit-application.md`).
2. Agents: read-only token test, delete-permission check, persistent watchdog, budget ledger in `state/`. No upload:
   the pilot downloads m350 from Hugging Face at the pinned revision.
3. Rehearsal on the cheapest droplet (~$0.05): launch, watchdog, kill switch, teardown, nothing left billing.

**Gate 3 (owner, go/no-go):** one page — Gate 1 exact, M3 trained and parity passed, M4 data ready, rehearsal clean,
Gate S passed (speculation with the loop), ledger at $0. The owner approves the pilot rental.

## M6. Hy4 pilot (rented, $26-40, cap $50)

1. Launch one MI300X; download m350 at `39c05295`, check sha256; build the prelude cache.
2. Pre-flight (first hour): memory (~128 GB est. at a 16k microbatch), one-row parity against the M3 Radiance dumps,
   T=3 check, decode under 10% of step time, tokens/s. Any failure tears down.
3. Steps 1-150; checkpoint every 25; results home every 30 min; stop rules (<200 tok/s, not training in 3 h, $50 per
   run, $100 for the pilot stage).
4. Export the adapter; tear down; verify nothing is left billing.

**Gate 4 (owner):** measured seconds per step → projected cost of steps 150-1,200; continue only if the whole job
projects under $350. Expected quality at step 150: about neutral.

## M7. Serve the trained adapter — desk any time after Gate 1, GPU after M6

1. Desk (Opus, 3-5 agent-days): path B on keptn's plugin (our branch) — load the adapter file, entry gate, mixers,
   per-pass LoRAs, coda; tests against the trainer's reference math with a synthetic adapter.
2. GPU: T=1 exact with the adapter loaded, T=2/T=3 run, speed at TP2.
3. Paired test of the pilot adapter on the held-out probe (expect no clear gain yet).

## M8. Full training run (rented, $50-200)

1. Top up data (~15M unique tokens, ~10 h GPU overnight, same engine).
2. Resume from step 150 to 1,200 in one or more rentals; each rental approved by the owner.
3. Evaluate locally: the fixed held-out half at T=1/2/3 and BetterBench at T=2/3.
4. If flat: one retry within the $350 (first: widen the core; then learning rate or ranks).

## M9. Reinforcement stage — optional, own approval

Port `train_fp8_rlvr.py` (Opus, 2-4 agent-days); 200 rented steps rewarding verified answers; evaluate as in M8. Only
if M8 shows promise and the budget allows.

## M10. Verdict and wrap-up

1. Full held-out set and BetterBench; decide whether to serve the looped model day to day.
2. Durability: the hunk list of our edits to keptn's plugin (`// hy4-loop` markers) and a script that re-applies and
   re-checks them on keptn's next release (or mainline Radiance once Hy4 lands there).
3. Plain-language explainer; archive the plans; offer what to keep running.

## Decisions

- 2026-12-02: learn the stack first; clear paired gain as the bar; up to $350 staged; DigitalOcean MI300X (Route 2);
  AMD credit application planned (not submitted until the owner says go).
- 2026-12-03: train on the served quant, not FP8; base model **m350** (replaces u3); engine **stock Radiance + keptn's
  r3.2** (replaces Code000's fork); **Opus for all agents**; standing GPU go; cards HIP 0+2 for TP1/TP2.
- M2 short; M3b Moonlight skipped; M5 real rehearsal; no u3 backup; don't contact alesha-pro or Jason Titus for now.
- Held-out staged (probe → half → full); Gate 2 target ~2,600 kept rows; parity is a local M3 gate; batched expert
  decode before M6.
- Open: a local 150-step run on 3-4 R9700s (possible, slow; not recommended over the pilot).

## Main risks and fallbacks

| Risk | Where it shows | Fallback |
|---|---|---|
| keptn's plugin changes fast (5 releases in 3 days; MoE "heavy development") | Any update | Pinned to r3.2; upgrade only on purpose, re-port with the hunk list, re-run Gate 1 |
| keptn's runtime kernels change numerics | Plugin upgrade | Weights unchanged, so the adapter stays valid; re-run exactness checks |
| QAT-tuned or EXL3-V4 m-series appears | Later | New weights = retrain; V3 keeps working (keptn, 2026-12-03) |
| Host RAM tight at TP2 (~107 of 121 GiB) | M1, M4, M7 | Loop buffers on the GPU only; smaller batch |
| ROCm PyTorch trouble on our cards | M3 | Note it; the pilot's pre-flight checks the same on MI300X |
| Held-out set too easy | M4 | Probe calibration; swap saturated families before collection |
| Data skew (source, difficulty) | M4 | Salted-hash order; stop rule; change the mix before renting |
| m350 decode slow on MI300X | M6 pre-flight | Batched Triton decode (before M6); fallback FP8 path kept |
| m350 ~20% slower than u3 to serve | M4, M7-M10 | Accepted; keptn's runtime updates speed the same files up |
| Radiance int8 activations vs trainer bf16 | M3 parity | Measured; tolerance calibrated from the engine's own numbers |
| Full run projects over $350 | Gate 4 | Owner decides: shorter run, more credit, or stop |
| Looping does not help Hy4 | M8 | One retry, then record the null result; the stack is learned either way |

## History (how we got here)

- **M0** (2026-12-02): report, trainer, data scripts, plugin path A, cloud scripts; reviewed; merged.
- **M1 attempt 1:** stock Radiance + keptn r3.1 refused IQR-V4 **u3** (it is built for EXL3). Owner chose Code000's
  engine fork; loop ported there (`de153052`), Gate 1 passed on u3 (70/56/48 tok/s at T=1/2/3).
- **Base model → m350:** same size as u3, KL 0.0128 vs 0.0178 (keptn's like-for-like), public and pinned upstream,
  decoder easier; u3 had been purged upstream. The fork served m350 (Gate 1 passed; 55.9/43.9 tok/s).
- **M2** on the fork: keep 11-20 (above).
- **Engine → stock + keptn r3.2:** with m350, the reason for the fork was gone; keptn confirmed the plugin runs on
  unmodified Radiance and is maintained in public. Code000's fork (`engine/`) is now a read-only reference.
- Details: `plan/hy4-serve-g0/` (M1 on the fork, research: `out/u3-native`, `out/mseries-*`, `out/inkling`) and
  `plan/hy4-m2-m3/` (M2, M3/M4 work in progress); both archive when their work is done.
