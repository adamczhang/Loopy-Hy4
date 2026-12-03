# m3-triton review (read-only)

m3-triton-review, 2026-12-03. Reviewed the uncommitted changes in worktree `t3-b4da79af-18c611660bdfa03e`
(branch `t3/m3-triton-implementation`, base `d000202`): `rad_triton.py`, `rad_weights.py`, `hy4_rad.py`, `cli.py`,
`tests/test_rad_device.py`, `tools/` (parity, train check, rad-decode-dump), and `out/m3-triton/` (RUNBOOK,
capture script, desk capture). No edits, GPU work, servers or builds. Paths below are relative to `trainer/`
unless they start with `out/`.

## Verdict

**The Triton decoder is sound and should stay bit-exact on gfx1201 and gfx942.** The harness and the train check
have gaps:

- **2 blockers.** The parity run can pass with a wrong router. Parity and the gfx1201 decode timing cannot run on one
  R9700, so M3's exit criteria move into the paid MI300X hour.
- **6 should-fix** and 5 nits.

## What I ran (light CPU only)

- Trainer suite with the project's ROCm venv (torch 2.15.0+rocm10.2, Triton 3.9.0): **88 passed, 8 skipped** (6.3 s).
- **My own Triton CPU-interpreter check on real m350, 28/28 bit-exact (FP32 and BF16).** It stages 20 experts per
  group, which crosses the 16-entry staging batch. It decodes experts 0, 15, 16 and 19 of `blk.37` gate_up
  (k3.5, split) and `blk.23` down (k4.5): full tensors, the suh/suh.1 boundary and the last 7 rows. This covers the
  multi-entry staging path that the shipped GPU test skips.
- CPU trunk decode speed (8 threads): 117–552 Melem/s by format. The one-time resident trunk (4.6 G elements) takes
  about 10–40 s, plus the file read.
- Read Triton 3.9's AMD backend, the fork's tap declarations, `exl3i_decode.c`, the engine's link line, and the
  build's archives.

## Q1. Triton expert decode on hardware

The decoder will very likely be bit-exact on gfx1201 and gfx942. Nothing in it depends on the hardware:

- **FMA:** `enable_fp_fusion=False` is passed explicitly (`rad_triton.py:151`). Triton 3.9 honours an explicit False:
  `knobs.py:505` has no environment override that re-enables fusion. The engine's own exl3quant is built with
  `-ffp-contract=off` for the same reason.
- **Fast-math:** none. The AMD backend sets f32 denormals to `ieee` (`backends/amd/compiler.py:680`). The values are
  far from the denormal range anyway.
- **Reductions:** none. Each FWHT is seven explicit butterflies in the reference order. `tl.reshape` keeps order
  (`can_reorder=False`), and `split`, `join`, `permute` and `trans` only move data.
- **BF16:** the rounding is integer round-to-nearest-even (`:58-62`). It does not use the hardware conversion, which
  gfx942 lacks. It equals torch's conversion for every finite value.
- **Integers:** the loads are int32, then a same-width cast to uint32, which is a bitcast. `>>` on uint32 is a
  logical shift (`core.py:1026`). Every shift amount is in 0..31 (`:45-46`), so LLVM has no poison case. The salt
  for zero-width lanes is not needed: the smallest stored rate gives a 2-bit width.

**The GPU test is too narrow** (should-fix, below). It covers one expert per (kind, rate) pair, stages that single
entry, and decodes only 131-row partial ranges. It never runs the full-tensor call that training makes, multi-entry
staging, or `RadExperts.decode_pair`.

## Q2. Parity harness: can it pass when the trainer is wrong?

**Yes, in three ways.**

1. **Router:** the hook at `m350_parity.py:87-88` discards the trainer's own top-k and weights. The trainer's whole
   router is therefore never compared:
   - the sigmoid
   - `e_score_correction_bias`
   - group-limited top-k
   - the normalisation
   - the ×3.998 scale (`hy4_layers.py:194-218`)

   Training uses that router unforced. The weight convention itself matches: both sides return normalised weights
   times the scale (`hyv4flash_moe.h:5,599`).
2. **Metric:** relative L2 of the whole 12,288-wide residual stream, with a 0.041 limit and no teacher forcing. A
   layer whose update is a few percent of the stream norm can be wrong (a zeroed attention, a missing Engram add, bad
   rope on some heads) and still pass.
3. **Tolerance:** 0.041, KL 0.01 and top-1 0.97 are borrowed from other host-parity gates (`:196-198`). They are not
   measured on m350. The fact that a bug fails has not been shown with any negative control. The prompt is one
   sentence repeated four times (`:22-26`), so copying inflates top-1 and lowers KL.

What is good:

- Indexer handling: the harness requires `index_nsel`=0 on every indexed layer. That is right at ≤256 tokens, and
  the pilot's `seq_len` of 2048 equals `index_topk`, so dense attention stays valid there too.
- Tap selection: layers {0, 1, 2 (SWA), 5 (indexed), 11, 21, 31, 41}, plus `stream_in` on the Engram layers,
  `final_hidden`, and the head (KL and top-1).
- The orientation probe (`:101-127`) runs on Radiance's own layer-11 inputs and needs transposed-down and swapped
  gate/up to do worse. Both would be grossly wrong, so the probe discriminates well. It covers one layer only.

The capture config is correct:

- `capture-tp2.sh:45-48`: `tp: 2`, `exl3i` in `kernels`, `RADIANCE_HY4_ENGRAM_EPS=f32`, ROCm core-10.1 (the version
  the engine was built with), loop variables unset.
- RUNBOOK.md:46: `HIP_VISIBLE_DEVICES=0,2`.
- Every tap name exists in the fork: `hyv4flash_moe.h:597-627`, `hyv4flash.cpp:890,1036,1084,1472`,
  `hyv4flash_indexer.h:425`.

**The sliding window is never exercised.** `sliding_window` is 512, and parity rows are ≤256, so the SWA mask never
binds. Training rows go up to 2048.

## Q3. Training check

**Locally it measures nothing.** The script forces Triton (`m350_train_check.py:88`), and the train phase stages the
packed experts of layers 11-41 (about 52 GB) at construction (`rad_weights.py:156-158`). That cannot fit a 32 GB
R9700.

On the MI300X it measures:

- the T=1 identity at init
- one profiled T=2 step at 16,384 tokens (per-document graphs, not a 16k graph; the runbook says so)
- peak allocated and reserved memory, including staging
- decode milliseconds per layer visit

**Against M6's pre-flight (plan.md:126) it covers memory and part of the decode timing.** It misses three things:

- **T=3:** the default is `--passes 2` (`:82`).
- **The "decode under 10% of step time" ratio** is not computed.
- **Tokens/s** comes from a single step. That step includes first-step warm-up and the overhead of 2 events per
  expert (`:33-38`).

## Q4. Performance

The trunk meets the review's S1 fix. It is decoded once at load (CPU, about 10–40 s) into resident BF16 on the device
(`hy4_rad.py:90,122,175` via `weights.read`), and nothing is re-decoded per call. Keeping the trunk decode on the CPU
is fine.

**The expert path is not fine.** `_FrozenRadMoE` (`rad_weights.py:104-116,124-135`) does the following:

- loops over up to 512 hit experts, one by one
- calls `torch.where` on each, which is a host sync
- makes two decode launches per expert
- runs about 10 eager ops per expert
- re-decodes in backward

**My estimate is about 100–300 µs per expert, so 50–150 ms per layer visit.** DESIGN.md plans 5–7 ms. The actual GEMM
work is only about 15–20 ms per visit at 16k tokens.

| Quantity | Estimate |
|---|---|
| Visits per document | ~139: T≈2.5 forward + replay + backward |
| Documents per pilot step | ≥16: `tokens_per_step` 32,768 at `seq_len` 2048 |
| Overhead per step | about **110–330 s**, against DESIGN's 24–50 s per 32k step |
| Throughput | about **100–300 tok/s** |

That throughput is at or below M6's **<200 tok/s stop rule**, so the pilot could stop itself. The train check will
measure the real figure.

## Q5. rad-decode-dump

The link plan is sound:

- The `CMakeLists.txt` link line matches the engine's own `rad-convert` line: rad_core as a whole archive, then
  json, simd, the vendor archives, FFmpeg, amdhip64 and hsa-runtime64 from core-10.1, and libquant.
- It also loads `exl3quant.so` for the `exl3i` decoder.
- Every archive and plugin exists in `engine/.worktrees/c9e9/build`.
- The archives have no OpenMP or relocatable-device-code undefined symbols; the HIP registration symbols come from
  libamdhip64. That explains why rad-convert's libgomp is not needed.
- `CMAKE_CXX_COMPILER` is g++-14, as in the engine build.
- `exl3i_decode_rows` accepts unaligned `row0` (`exl3i_decode.c:155-165`), and trellis ranges are aligned to the
  run.

The build command (RUNBOOK.md:21-23) is right:

- the configure step is light and stays outside the lock
- `flock -x heavy.lock ninja … -j32` runs inside it
- one translation unit, about 10–30 s

## Q6. Runbook: order, estimates and cards

All of these steps go under the heavy lock, one at a time. Check drive temperatures before the m350 loads. Never use
HIP 4.

| # | Where | Step | Cards | Estimate |
|---|---|---|---|---|
| 0 | RED | `findmnt`; temperatures; check that HIP 0 = PCI 03 and HIP 2 = PCI 09 | – | 1 min |
| 1 | RED, heavy CPU | configure and build rad-decode-dump, then `pytest -k engine_decode_dump` | – | 1–2 min |
| 2 | RED, GPU TP1 | `pytest test_rad_device.py` (6 pairs; JIT on first use), plus the widened test (S4) | HIP 0 (or 2) | 2–5 min |
| 3 | RED, GPU TP1 | **new:** one-layer decode timing on gfx1201 (stage 1 layer, about 1.7 GB; decode 512 pairs) | HIP 0 | 2–5 min |
| 4 | RED, GPU TP2 | `m350_parity.py prepare`, then `capture-tp2.sh` (cold load of 139 GB from SERVE; disk-heavy) | HIP 0+2 | 10–15 min |
| 4b | RED, GPU TP2 | **new:** a second capture at about 1,024 tokens, for the SWA window | HIP 0+2 | 5–10 min |
| 5 | RED, GPU TP1 | **new:** layer-wise parity, teacher-forced, staging one layer at a time | HIP 0 | 20–40 min |
| 6 | MI300X | sha256 marker and prelude cache; then full free-running `compare` | 1× MI300X | 5–15 min, plus the cache |
| 7 | MI300X | train check: T=1, then two T=3 steps; memory, decode fraction, tok/s | 1× MI300X | 10–20 min |

As written, the runbook has steps 1, 2, 4, 6 and 7 only. It sends all parity to the MI300X.

## Findings

| # | Where | Sev | Failure scenario | Fix |
|---|---|---|---|---|
| B1 | `tools/m350_parity.py:81-90,177-179` | blocker | A bug in the trainer's router (bias, group top-k, normalisation, scale) passes parity, because the captured routes replace the trainer's. The pilot then trains on a base whose routing differs from Radiance's. Teacher and student share the bug, so the loss still falls, and nothing shows until M7. | In `hold`, record `result` before overriding it. Add the `dbg.router_logits.{i}` tap (f32, declared at `hyv4flash_moe.h:595`). Gate on logits rel-L2, top-k set overlap, and weight error on matching experts, on every routed layer. |
| B2 | `out/m3-triton/RUNBOOK.md:49,58`; `m350_parity.py:140` | blocker (M3 exit) | plan.md M3 step 6 and its exit need layer parity, and decode ms per visit on gfx1201, on one R9700. The comparator loads the `online` phase, which stages the experts of all 41 MoE layers (about 69 GB), so it runs only on the MI300X. A parity failure is then first seen in the paid first hour, and the pre-flight rule tears down the pilot with no local way to debug. | Add a teacher-forced `--layerwise` mode that feeds each tapped layer Radiance's `resid.{i-1}` and stages one layer's experts at a time (about 1.7 GB plus about 12 GB of trunk fits 32 GB). Run it locally as step 5. Keep the free-running compare for the MI300X. Add a one-layer decode-timing step on HIP 0. |
| S1 | `m350_parity.py:93-98,154-159,196-198` | should-fix | The residual-stream rel-L2 at 0.041 tolerates a wrong layer whose update is under about 4% of the stream norm. The tolerances are not calibrated on m350, and no test shows that a bug fails. | Compare each layer's update (`resid.i` − `resid.{i-1}`) and sub-block taps. Add negative controls that must fail: zero one attention output, drop the layer-21 Engram, swap two layers. Set limits from a measured floor, for example the engine at TP1 vs TP2 or the libavx vs GPU experts, then a multiple of it. Report the int8-activation effect, as plan M3.6 asks. |
| S2 | `m350_parity.py:18`; `capture-tp2.sh:18` | should-fix | `sliding_window`=512 never binds at ≤256 rows, while training rows reach 2048. A wrong SWA mask passes parity. | Add a second capture at about 1,024 tokens: `max-num-batched-tokens 1024`, `RADIANCE_DUMP_BYTES` ≥ 26 MB, and `_MAX_ROWS` as a flag. Below 2048 the indexer stays dense. |
| S3 | `rad_weights.py:104-116,124-135` | should-fix | The serial per-expert loop with a host sync per expert costs about 50–150 ms per layer visit, against the planned 5–7 ms. That is about 110–330 s per 32k step, about 100–300 tok/s, which can trip M6's <200 tok/s stop rule. | Decode a layer's hit experts in one launch: the packed planes are already contiguous per group, so a 3-D grid over (expert, row-block, column-block) writes into the budgeted 7.25 GB layer bank. Sort tokens by expert once (`argsort`), not with 512 `torch.where` calls. Use grouped or batched GEMMs, and share the decode between replay and backward. |
| S4 | `tests/test_rad_device.py:15-18,47-49,72-75` | should-fix | Multi-entry staging (batches of 16, index i in a group), full-tensor decode, other layers and the provider path are untested on the GPU. A staging-index bug would pass the gate. | For each pair, stage a whole layer's 512 entries. Decode experts {0, 15, 16, 511} as full tensors through `RadExperts.decode_pair`, on two layers. My interpreter run shows this passes on CPU. |
| S5 | `tools/m350_train_check.py:82,88,105-123` | should-fix | It cannot run on a 32 GB card. One profiled step reports tokens/s that include warm-up and event overhead. There is no T=3 run and no decode fraction, which M6's pre-flight needs. | Add `--passes 3`. Run two steps: report the unprofiled second step's tok/s, and the profiled step's decode-ms / step-ms. Add a `--layers 11-20` local mode (about 17 GB packed) for a gfx1201 run. |
| S6 | `out/m3-triton/RUNBOOK.md:51-54,64-73` | should-fix | The compare command uses `$PILOT`, `$PYTHON` and `$CFG_M350` before the section that defines them. Pasted in order, it fails, or uses stale shell values. | Move the compare after the MI300X environment block, or define its variables inline. |
| N1 | `rad_weights.py:64` | nit | Every `exl3i` entry is sent to Triton. A non-expert `exl3i` tensor, which m350 does not have today, would raise a KeyError. | Fall back to the CPU decoder when `entry.name` is not staged. |
| N2 | `capture-tp2.sh:49` | nit | `exec radiance` has no timeout. A capture that hangs holds the heavy lock and both cards indefinitely. | `exec timeout 1800 …`. |
| N3 | `m350_parity.py:22-26` | nit | The prompt repeats four times, so copying inflates top-1 and lowers KL. | Use a varied prompt (math, code, chat) of about 200 tokens. |
| N4 | `m350_train_check.py:33-38` | nit | Two events per expert (about 140k per document) slow the profiled step. | Profile one document only, or time each visit. |
| N5 | `rad_triton.py:58-62` | nit | Manual round-to-nearest-even maps NaN to ±Inf or another NaN, while torch keeps NaN. The values are finite today. | Comment it, or let the BF16 test assert the output is finite. |
