# Hy4-flash loop adapter: critical path

The route from today (2026-12-03) to a trained, tested Hy4-flash loop adapter served by Radiance. Each milestone below
is one PM plan (`plan/<name>/`), run with the PM skill, in this order. A milestone starts only when the one before it
has passed its gate, except where "runs alongside" says otherwise. All times and costs are estimates until measured.

**Goal (owner, 2026-12-02):** learn the training stack; a quality gain on Hy4 is the bonus.
**Quality bar:** a clear paired gain (about +2 points on held-out questions, two passes against one) and no BetterBench
regression.
**Budget:** up to $350 of rented GPU, staged; $50 per run, $100 for the pilot stage. Each rental needs the owner's OK.
**Fixed choices:** loop layers 11-20 of 42 (coda corrections on 21-28), one MI300X 192 GB on DigitalOcean ($2.59/h),
pilot = the first 150 steps of the 1,200-step run. **Engine (owner, 2026-12-03, later the same day):** unmodified stock Radiance v2.4.1 + keptn's plugin repo
`codeberg.org/keptn42/radiance-exl3-oot` pinned at `exl3-2.4.1-r3.2` (cloned to `keptn/`, our loop on a local branch
`hy4-loop/port-r3.2`). Code000's fork (`engine/`, loop at `de153052`) is retired to a read-only reference.
**Base model: keptn's EXL3-V3 m350** (owner, 2026-12-03), trained and
served natively: the frozen base and the T=1 teacher are the m350 file we serve (`keptn/hy4-flash-exl3`, pin revision
`39c05295`), not Tencent's FP8 weights and no longer IQR-V4 u3 (`plan/hy4-serve-g0/out/mseries-*/REPORT.md`). Coding on Codex gpt-6.2-sol; research and reviews on Opus.
**Machine rule:** one heavy or GPU job at a time, under the shared lane lock
(`flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`).

## Overview

| # | Milestone (PM plan name) | Proves | Our GPU lane | Cash | Owner |
|---|---|---|---|---|---|
| M0 | Desk prep (`hy4-loop-report`, `hy4-loop-build`) | Code exists and passes CPU tests | 0 | $0 | done |
| M1 | Hy4 serves here (`hy4-serve-g0`) | Code000's engine fork serves Hy4 (u3, then m350); loop ported, builds, exact at λ=0 | ~4 h | $0 | gate 1 (passed) |
| M2 | Untrained loop test (`hy4-untrained`) | Layers 11-20 are a sensible block | 2-6.5 h | $0 | - |
| M3 | First real training (`trainer-smoke`) | Trainer runs on ROCm; m350 decoder bit-exact; layer parity with Radiance m350 | 3-5 h | $0 | - |
| M4 | Pilot data (`hy4-pilot-data`) | ~5M tokens of verified Hy4 answers + held-out test set | ~3 h | $0 | gate 2 |
| M5 | Cloud ready (`cloud-ready`) | Accounts, tokens, real-cloud rehearsal leaves nothing billing | 0 | ~$0.05 | accounts; gate 3 |
| M6 | Hy4 pilot (`hy4-pilot`) | Real step time and falling loss on Hy4 m350 | 0 | $26-40 (cap $50) | approve; gate 4 |
| M7 | Serve the adapter (`hy4-serve-b`) | Radiance loads a trained adapter; T=1 exact, T=2 runs | ~5 h | $0 | - |
| M8 | Full training run (`hy4-full-run`) | Steps 150-1,200; first real quality verdict | ~14 h | $50-200 | approve each rental |
| M9 | Reinforcement stage, optional (`hy4-rlvr`) | Whether alesha's second stage adds a gain | ~4 h | $40-130 | own approval |
| M10 | Verdict and wrap-up (`hy4-verdict`) | Quality bar met or not; durable, documented project | ~4 h | $0 | decides |

Critical path: M1 → M4 → M5 → M6 → M8 → M10. M2, M3 and the code half of M7 fit around it (see each).
Calendar if nothing goes wrong: M1-M5 about 3-4 days; M6 one day; M7-M8 one to two weeks; M9-M10 one week.

## M0. Desk prep — done

Report, trainer (Qwen2.5, Moonlight, Hy4 backends), data scripts, plugin path A (unbuilt), DigitalOcean run scripts
with watchdog, kill switch and budget ledger. Reviewed by Opus; merged to local `main` at `86bacfa`; nothing pushed.
Details: `plan/archive/hy4-loop-report/`, `plan/hy4-loop-build/` (archive it when M1 starts).

## M1. Hy4 serves here (`hy4-serve-g0`)

Everything after this needs Hy4 running in Radiance on our cards: the data in M4 comes from it and the adapter is
served by it.

**Changed 2026-12-03 (owner's choice B at the first Gate 1):** stock Radiance 2.4.1 + keptn r3.1 cannot serve u3
(no kernel for u3's routed-expert gate_up codes), so M1 builds inside Code000's engine fork
(`RadianceHy4Flash`, version 2.2.0), cloned privately to `engine/` (git-excluded, nothing pushed).

1. Build the fork at `855f2b6b` and reproduce Code000's recorded greedy hashes on u3 at TP2 (done: 4 of 4 match,
   80 tok/s single client, 107.5 GiB host RAM peak). Then build their current `c9e93c74` and smoke-test u3; port onto
   `c9e93c74` if u3 serves there (the tree upstream will take), else onto `855f2b6b`.
2. Port our loop code (path A: loop/Engram headers, `kernels/hy4loop`, ~180 host lines) onto the fork's `hyv4flash`
   on a local branch in `engine/` (Codex), Opus review, build. ~45 min heavy lane.
3. Exactness check: two passes with the second set to change nothing (λ=0) must equal one pass, bit for bit. ~10 min GPU.
4. A test that the plugin reads a synthetic adapter file of the contract format (for M7).

**Gate 1 (owner):** u3 serves on the fork with the loop built in, and the λ=0 check is exact. **Passed 2026-12-03**
(`de153052` on `hy4-loop/port-c9e93c74`): T=1 = stock and controls-T=1 = T=2 λ=0, bit for bit; 70 / 56 / 48 tok/s at
T=1/2/3.

**Then the engine moved to stock Radiance + keptn's plugin r3.2 (owner, 2026-12-03).** The loop is re-ported there
(path A updated with the fork port's reviewed fixes) and Gate 1 is re-run on it, m350, TP2 on HIP 0+2. The fork
results below remain the reference.

**Then the base moved to m350 (owner, 2026-12-03).** The same build serves m350 with `exl3i` added to the YAML's
kernels line; Gate 1 (b) passed on m350 (55.9 / 43.9 tok/s at T=1/2). Left: (a) loop-off vs stock on m350 (~15 min GPU).
Path A (keptn's plugin on stock 2.4.1) was written for EXL3 experts and stays the unbuilt fallback engine.

## M2. Untrained loop test (`hy4-untrained`) — runs after M1, before M6

1. Untrained loop on layers 11-20 and at least one alternative (21-30), with damping settings; paired probe scores
   against stock. Short version, ~2 h GPU (owner, 2026-12-03).
2. Record how much an untrained second pass hurts, and whether 11-20 holds up.

**Exit:** layer block confirmed (or changed before any training). Not on the critical path for data; can run while
M5's owner steps wait.

## M3. First real training (`trainer-smoke`) — runs after M1, before M6

1. ROCm PyTorch venv in the project (torch 2.15.0+rocm10.2, Triton 3.9.0; never `expandable_segments`).
2. Qwen2.5-0.5B smoke train on one R9700: loss falls, checkpoints and resume work, export round-trips. 2-4 h GPU.
3. Small data from M4's scripts on Qwen2.5 (or a stub set) so the data → trainer path is exercised for real.
4. m350 base path in `trainer/` (~5.5 agent-days, 4.5-7, Codex): `.rad` reader; torch decoders for the trunk formats
   (u5 trellis, i8, Engram rows; byte-identical to u3's) and the EXL3-V3 `mad` routed experts (reference: keptn's
   `exl3i_decode.c`; numpy probe already bit-exact on 3 tensors); `load_hy4_rad()`; Triton decode into a per-layer
   BF16 scratch.
5. `rad-decode-dump`, a small out-of-tree tool linked against the M1 engine build (no engine edits): the torch decoders
   must match the engine's `enc_decode_rows` **bitwise in f32** for chosen tensors of every format.
6. Layer-wise parity on one R9700 against Radiance m350 debug taps (rows ≤256 tokens; conditioned on Radiance's router
   and indexer choices; tolerance from the engine's own host-parity numbers; report the effect of int8 activations).
   ~1 h GPU.

**Exit:** the trainer has trained something real; the m350 decoder is bit-exact; layer parity is within tolerance;
decode ms per layer visit measured on gfx1201. If ROCm PyTorch fails on gfx1201: note it and move on; the pilot runs
on a different AMD chip (MI300X) and its own first hour checks the same things.
**M3b, Moonlight practice run:** skipped (owner, 2026-12-03).

## M4. Pilot data (`hy4-pilot-data`)

1. Build the prompt pool (math, code, science, chat; decontaminated) and freeze a **held-out test set and probe set**
   that training never sees (needed for the quality bar in M8 and M10). Weight both toward reasoning, math and code:
   knowledge questions don't improve with extra passes (Inkling 2 Mini; `plan/hy4-serve-g0/out/inkling/REPORT.md`).
2. Collect Hy4's own answers on Radiance m350 (Tencent's recommended sampling, 50% direct / 50% thinking, 2,048-token
   rows) — ~5M tokens for the pilot, ~2-2.5 h GPU. Verify, tokenise, write the manifest.
3. Check the drop rate by source and difficulty (stop rule on skew).

**Gate 2 (owner):** data counts, drop rates and a few samples shown; the owner says it looks right.

## M5. Cloud ready (`cloud-ready`) — owner steps can start alongside M2-M4

1. Owner (~15 min): DigitalOcean account, card, $50 prepayment, two tokens (run + delete-only), pasted into secure
   cards; submit the AMD credit application (text ready in `plan/hy4-loop-build/out/cloud-ops/amd-credit-application.md`;
   ~3 business days; 30 days once granted).
2. Agents: read-only token test; confirm DigitalOcean checks delete permission before "not found"; install the
   persistent watchdog; initialise the budget ledger in `state/`. No upload: the pilot downloads m350 from Hugging
   Face (public, ungated) at the pinned revision; the rehearsal checks that download path on a small file.
3. Rehearsal: the full lifecycle on the cheapest non-GPU droplet (~$0.05): launch, watchdog, kill switch, teardown,
   verify nothing billable is left.

**Gate 3 (owner, go/no-go):** one page — M1 exact, M3 trained, M4 data ready, rehearsal clean, ledger at $0. The owner
approves the pilot rental.

## M6. Hy4 pilot (`hy4-pilot`)

1. Launch one MI300X; provision; download m350 from Hugging Face at revision `39c05295` (129.5 GiB) and check its
   sha256 against our SERVE copy; build the prelude cache.
2. Pre-flight (first hour): memory fit (~128 GB est. at a 16k microbatch), one-row parity
   against the Radiance m350 tap and logit dumps made in M3, T=3 check, decode under 10% of step time, measured
   tokens/s. Any failure tears down.
3. Train steps 1-150 of the 1,200-step schedule; checkpoint every 25; results home every 30 min; stop rules
   (<200 tok/s, not training in 3 h, cap $50 per run, $100 for the pilot stage).
4. Export the adapter; tear down; verify nothing is left billing.

**Gate 4 (owner):** measured seconds per step → projected cost of steps 150-1,200. Continue to M8 only if the whole
job projects under $350. Expected quality at step 150: about neutral (it is a measurement, not a finished adapter).

## M7. Serve the adapter (`hy4-serve-b`) — code alongside M2-M6, GPU after M6

1. Desk (Codex, 3-5 agent-days, can start any time after M1): plugin path B — load the adapter file, entry gate,
   mixers, per-pass LoRAs, coda; tests against the trainer's reference math with a synthetic adapter.
2. GPU after M6: build, T=1 exactness with the adapter loaded, T=2 runs, speed at TP2 (expect ~45-58 tok/s).
3. Paired test of the pilot adapter, T=2 against T=1, on the held-out set (expect no clear gain yet).

**Exit:** a trained adapter runs in Radiance. Needed before M8's evaluations.

## M8. Full training run (`hy4-full-run`)

1. Top up data to ~15M unique tokens on Radiance (~10 h GPU, can run overnight).
2. Resume from the step-150 checkpoint to step 1,200 on DigitalOcean (or the AMD credit if granted), in one or more
   rentals within the budget ledger. Each rental approved by the owner.
3. Evaluate locally (free): paired held-out test, T=2 and T=3 against T=1, and BetterBench at T=2 and T=3 (T=1 is
   bit-identical to stock, so a regression can only show at T>1).
4. If flat: one retry of the run with changed settings within the $350. First choice: widen the core (more layers
   looped; +1-2 agent-days for the Engram rule); then learning rate or ranks.

If M6 measured decode overhead over 5%, first do the exact speed-up (fuse the decode into the grouped GEMM; ~1
agent-day).

**Exit:** a verdict against the quality bar, or a documented "no gain" after the retry.

## M9. Reinforcement stage — optional, own approval (`hy4-rlvr`)

1. Port the reinforcement trainer (`train_fp8_rlvr.py` in loopedqwen-next; 2-4 agent-days, Codex).
2. 200 steps rewarding verified-correct answers with 2-3 passes; rented; evaluate as in M8.

Only if M8 shows promise and the budget allows.

## M10. Verdict and wrap-up (`hy4-verdict`)

1. Final paired evaluation and BetterBench; decide whether to serve the looped model day to day (quality vs speed).
2. Durability: document every edit to the fork's `hyv4flash` files and add a script that re-checks them after a
   rebase onto Code000's next commit or onto upstream Radiance when Hy4 lands there.
3. Plain-language explainer of what was learned; archive the plans; offer what to keep running.

## Decisions (owner interview, 2026-12-03)

- M2: **short** untrained test (~2 h GPU).
- Base model: **EXL3-V3 m350**, trained and served (owner, 2026-12-03; replaces u3). Serve with `exl3i` in the kernels
  line and `RADIANCE_HY4_ENGRAM_EPS=f32` to match keptn's quality numbers and the trainer.
- M3b Moonlight practice run: **skipped** (native-quant training makes it a different code path).
- M5: **real rehearsal** on the cheapest droplet. No upload or bucket needed (m350 downloads from Hugging Face).
- u3 backup to BIG1: **no** (owner's call); u3 is now only a reference point.
- Contacting alesha-pro or Jason Titus: **not now**.
- After Gate 1: **overlap** M3's m350 decoder work (Codex, desk) with M2 and M4 on the GPU lane, one GPU job at a time.
- GPUs: standing go; the lane rules still apply. Rentals, sign-ups and spending still need the owner's OK.
- Still open: a local 150-step run on 3-4 R9700s (possible, ~5-17 h, not recommended over the rented pilot).

## Main risks and fallbacks

| Risk | Where it shows | Fallback |
|---|---|---|
| keptn r3.1 does not serve u3 | M1 (happened) | Building inside Code000's engine fork (owner chose B) |
| Code000's fork moves on under our port | Any time | Port pinned to one commit; re-port with the edit list and re-check script (M10) |
| Host RAM is tight at TP2 (107.5 GiB peak, ~6 GiB free) | M1 exactness, M2, M7 | Keep loop buffers on the GPU; smaller batch; measure before M2 |
| ROCm PyTorch trouble on our cards | M3 | Skip the local smoke; rely on the pilot's pre-flight |
| Data skews toward easy problems | M4 | Change the mix or limits before renting |
| m350 decode slow on MI300X | M6 pre-flight | Compiled or Triton decode; fallback: the FP8 path (`fp8.py`) kept as-is |
| keptn changes or purges the m-series | Any time | keptn (to the owner, 2026-12-03): EXL3-V3 m-series is stable, no re-quant planned; only runtime kernels change. Pin `39c05295` (SERVE copy sha256-verified 2026-12-03) |
| keptn's runtime kernels change numerics | Any engine update | Weights unchanged, so the adapter stays valid; re-run the exactness checks after any engine/plugin update |
| A QAT-tuned or EXL3-V4 m-series appears | Later | New weights = retrain the adapter (or stay on V3, which keptn says keeps working) |
| m350 ~20% slower than u3 (56 vs 70 tok/s at T=1) | M4, M7-M10 | Accepted for quality and durability; m410 if quality matters more |
| m350 stores core layers 11-15 at 2.5 bits | M2, M8 | M2's untrained test shows whether the block suffers; widen or move the core |
| Radiance int8 activations vs trainer bf16 | M3 parity | Measured in M3; parity conditioned on Radiance's choices |
| Full run projects over $350 | Gate 4 | Owner decides: shorter run, more credit, or stop |
| Looping does not help Hy4 | M8 | One retry, then record the null result; the stack is learned either way |
| Hy4 lands upstream and replaces keptn's plugin | Any time | Move our ~180 lines of edits onto the official plugin (1-3 agent-days) |
