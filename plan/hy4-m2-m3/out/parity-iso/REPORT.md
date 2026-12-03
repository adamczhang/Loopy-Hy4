# parity-iso: S1 fix and isolated-MLP parity check (2026-12-03)

Worktree `t3-b4da79af-18c611660bdfa03e` (branch `t3/m3-triton-implementation`, on `f6ee293`), **uncommitted**:
`rad_weights.py`, `tools/m350_parity.py`, `tests/test_expert_staging.py`, new `tests/test_parity_isolation.py`
(+265/−52). No GPU used. The CPU work ran under the heavy lock.

## 1. S1: eager staging with no budget

- `RadExperts.__init__` now registers both banks, and, when `budget_bytes is None`, leases them straight away
  (gate/up, then down). This is the same order and timing as `3cf3d79`'s `stage()` at load.
- With a budget (the local train check), banks are still staged on first decode.
- The parity harness still loads one layer at a time, so its guards hold. Its per-layer peak equals that layer's banks.
- Tests:
  - New `test_rad_experts_stage_at_load_without_a_budget` pins the upload order, the byte count, and that a later
    decode lease is a no-op. It fails on `f6ee293` because nothing is staged at load there.
  - `test_rad_experts_register_lazily` became `..._with_a_budget`.

## 2. Isolation harness (`m350_parity.py compare`); the gate is unchanged

| flag | what it does |
|---|---|
| `--isolate-mlp` | On each detail layer, runs the trainer's MLP and `post_mlp_layernorm` on the engine's `ffn_in_norm` tap and compares the result with the `mlp_out` tap at 2^-7. Diagnostic only: reported as `isolated_mlp`, never added to `failures`. |
| `--trainer-floor` | Reruns each layer in f32 on the same engine input: half-precision weights are upcast in place and restored bit-exactly, with f32 masks. Routed Triton experts stay BF16. Gives the f32 error against the engine and the trainer's own BF16-vs-f32 floor. |
| `--proposed-limits` | **Off by default; needs `--trainer-floor`.** Gates resid, ffn_in and mlp_out with `max(2^-7, 2×engine floor, 2×trainer floor)`. |
| `--chained` | Uses the per-layer loader, but each layer takes the trainer's own output from the embedding. Measures drift and the head against the end-to-end floor. |
| `--layers 0,1` | Runs only the listed layers (no head check). |
| `--report P` | Writes the JSON to `P` and a per-layer table to `P.md`, so the capture's `parity.json` is not overwritten. |

The harness also runs on a CPU device (host decode) for desk checks of dense layer 0.

## 3. Result: layer 0 on CPU (real m350, real short capture; `cpu-layer0.json` and `.md`)

Run with `--layers 0 --isolate-mlp --trainer-floor`. The BF16 numbers reproduce the GPU run exactly
(resid 0.0140, ffn_in 0.0104, mlp_out 0.0303).

| tap | BF16 err | f32 err | engine floor | trainer floor | current limit | proposed limit |
|---|---|---|---|---|---|---|
| isolated mlp_out | **0.0139** | 0.0135 | 0 | 0.0034 | 0.0078 | 0.0078 (kept at 2^-7) |
| residual | 0.0140 | 0.0128 | 0 | 0.0067 | 0.0078 | 0.0134 |
| ffn_in | 0.0104 | 0.0090 | 0 | 0.0057 | 0.0078 | 0.0113 |
| mlp_out (chained) | 0.0303 | 0.0278 | 0 | 0.0137 | 0.0078 | 0.0274 |

**The isolated dense MLP is 1.4% off, and running it in f32 does not help (1.35%).** So the cause is not the
trainer's BF16 arithmetic.

**Cause: keptn's int8 activations, an engine-side precision effect.** keptn's dense `GatedMlp` quantises its input
with `had_quant_act_i8g` (128-wide Hadamard, per-group amax/127, RNE; `libr4d_hy4flash/r4d_q8.h`).
`EXL3I_MOE_MODE=f16` does not switch that off, which is why the engine floor is 0 at layer 0. The emulation
(`int8_emulation.py`, results in `int8-emulation.json`) applies that quantiser in the trainer's f32 MLP:

| emulated quantisation | error vs engine | change vs clean f32 |
|---|---|---|
| none (clean f32) | 0.0135 | — |
| gate_up input | **0.0048** | 0.0126 |
| both inputs | 0.0052 | — |

The remaining error is spread evenly: the worst row is 2.0% against a median of 1.3%, and the top 5 rows carry 6% of
the squared error. So no single token causes it. **The weights, layout and activation function match.** The 1.4% is
the engine's int8 activations, and neither floor measures it.

**Consequence for the proposed limit:** `max(2^-7, 2×engine, 2×trainer)` is still too tight at layer 0.
- The residual would fail: 0.0140 against a limit of 0.0134.
- The chained mlp_out would fail: 0.0303 against 0.0274.
- Only ffn_in would pass.

**Recommendation (for the PM; not applied):** add a third floor term, the trainer's f32 MLP with the emulated int8
input quantiser against without it (0.013 at layer 0), measured per layer. Or ask keptn whether a capture can run the
dense, shared and attention linears with bf16 activations. The attention linears probably take int8 codes as well
(`Lin::feed`), which would explain ffn_in's 1.0% at layer 0, but that is not verified.

## 4. CPU tests

`pytest trainer/tests` with `HY4_M350_RAD` set: **111 passed, 7 skipped** (6 GPU-only, 1 needs
`HY4_RAD_DECODE_DUMP`). The fixer's run had 101 passed and 6 skipped; this adds 11 new tests and renames one.
Run at 12:13 PM CT, after all code changes (`cpu-suite.log`).

## 5. GPU step for the PM (HIP 0 only, heavy lock inside, about 10 min)

    /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/parity-iso/run-gpu.sh 2>&1 | tee /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/parity-iso/run-gpu.log

The script runs two steps:
- **(a)** all 42 layers with `--layerwise --isolate-mlp --trainer-floor`, written to `iso-short.json` and `.md`
  (about 4-5 min);
- **(c)** `--chained`, written to `chained-short.json` (about 3 min).

`summarize.py` then writes `gpu-summary.md`. The script checks drive temperatures and that HIP 0 is bus 03 before each step.

**Pass or fail.** The gate's own exit code will still be 1, because the gate is unchanged. Read the summary's verdicts
on the isolated mlp_out at layers 1, 2, 5, 11, 21, 31 and 41:

| verdict | isolated mlp_out | meaning |
|---|---|---|
| `precision` | ≤ max(2^-7, 2×floors) | the MoE matches |
| `int8-activations` | ≤ 0.026, twice the int8 effect at layer 0 | engine int8 on the shared expert and latent projections; layer 0's 0.0139 lands here |
| **MISMATCH** | > 0.05 | a real fault: a wrong expert, layout or weight gives errors of order 1 |

Chained run (c): drift at layers 11 and 41 should stay within the end-to-end floor limits, with head KL ≤ its limit.
If they do not, the trainer's activations drift in a way that would bias training.
