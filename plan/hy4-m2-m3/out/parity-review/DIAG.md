# parity-review, Part 2: why (d) short fails at layers 0-1

This analysis was done at a desk, 2026-12-03, from `out/parity-fix/d-short.json` and the BF16 taps in `out/m3-triton/capture-short{,-f16}-20261203-100453`. The tap statistics come from `tap_stats.py` in this folder, run with numpy and no torch:
`python3 -I tap_stats.py <served capture> <f16 capture>`.
No engine and no GPU were used.

## Verdict

**The gate's limit is wrong for these layers. There is no evidence of a real mismatch at layers 0-1, but that is not proven yet. One isolation check would settle it.**

The failures come from three things:

1. a floor that is structurally zero at layers 0-1;
2. an end-to-end floor applied to an error measured one layer at a time;
3. a provisional 2^-7 that is a misread of keptn's bound.

On every layer the trainer's errors are at the scale of BF16 arithmetic, and layers 0-1 are not outliers.

## Evidence

**Layer 0 has a dense MLP; layer 1 is the first MoE layer.** `plan.json` lists `routed_layers` = 1..41, and `staged_expert_bytes` = 0 at layer 0. The Engram sits on layers 1, 11, 21 and 31. That means layer 0 fails with no Engram and no routed expert involved, so `RADIANCE_HY4_ENGRAM_EPS` and the int8 MoE path cannot be the cause there. At layer 1 the `engram_update` is 0.0070 and passes its check.

**1. The floor is zero at layer 0 by construction.** The `-f16` captures change only `EXL3I_MOE_MODE`, which switches int8 activations for routed launches. Served and f16 taps are bit-identical (0.00000) at every tap in layer 0, and at every tap in layer 1 that comes before the MoE (`ffn_in_norm.1`, `resid_mid.1`). The first nonzero value is `mlp_out.1` = 0.0038. So `tap_lim = max(2·floor, 2^-7)` falls back to the provisional 2^-7 exactly at layers 0-1, and nowhere else.

**2. Deeper layers compare an accumulated floor with a per-layer error.**
- The floor is the distance between two full engine runs, so it grows with depth: `resid` goes 0.0014 → 0.0044 → 0.022 (layer 5) → 0.13 (layer 41).
- The trainer's error is measured one layer at a time, from the engine's own input, so it does not grow: `resid` stays between 0.004 and 0.021 on all 42 layers.
- As a result, the limits loosen with depth: 0.0078 at layers 0-1, but 0.26 for `resid` and `mlp_out` at layer 41.
- **The gate is too tight at layers 0-1 and has almost no teeth past layer 5.** That is the larger problem.

**3. The 2^-7 rel-L2 limit is not keptn's figure.** keptn's `plugins/exl3i/README.md:60-62` bounds `y` at "one bf16 ulp of the largest output (max |ref| / 128)". That is a *max-abs* bound for one exl3i MoE operation against its own host reference. Converted to rel-L2 on these taps, max|ref|/(128·rms) is 0.10-0.42 (peak factor 13-53). The harness uses 2^-7 = 0.0078 as a *rel-L2* limit for a whole layer, compared across two different implementations (torch BF16 on decoded weights against fused exl3i kernels). That is 13-50 times tighter than keptn's own bound.

**4. Layers 0-1 are not outliers.** The trainer's error, measured against the served engine, one layer at a time:

| layer | MLP | ffn_in | mlp_out | mlp_out / ffn_in | attn update (limit) | resid |
|---|---|---|---|---|---|---|
| 0 | dense | **0.0104** | **0.0303** | 2.9 | 0.0129 (0.0138) | **0.0140** |
| 1 | MoE+Engram | 0.0072 | **0.0184** | 2.6 | 0.0188 (0.070) | 0.0062 |
| 2 | MoE | 0.0047 | 0.0135 | 2.9 | 0.0091 | 0.0041 |
| 5 | MoE | 0.0045 | 0.0245 | 5.4 | 0.0093 | 0.0110 |
| 11 | MoE+Engram | 0.0064 | 0.0264 | 4.1 | 0.0149 | 0.0061 |
| 21 | MoE+Engram | 0.0075 | 0.0205 | 2.7 | 0.0153 | 0.0130 |
| 31 | MoE+Engram | 0.0074 | 0.0275 | 3.7 | 0.0219 | 0.0075 |
| 41 | MoE | 0.0088 | 0.0203 | 2.3 | 0.0183 | 0.0092 |

- `mlp_out` is the trainer's `post_mlp_layernorm` output, with rms ≈ 0.8-1.0 on every layer, so its rel-L2 measures direction error.
- `mlp_out` is chained inside the layer: the MLP receives the trainer's own `ffn_in`, not the engine's. Its error therefore includes the attention error carried forward.
- The ratio of MLP output error to input error is 2.3-5.4 on every layer, and layers 0-1 sit in the middle of that range.
- The engine shows the same amplification against its own floor. A 0.43% change in `ffn_in.2` gives 1.71% in `mlp_out.2` (4.0×), and at layer 11 the ratio is 2.9×.
- So the dense MLP at layer 0 adds no more error than its input error predicts. A wrong weight, layout or activation would show errors of order 1, not 3%.

**5. The layer-0 residual failure is a limit problem, not a separate error.**
- `update_rel_l2` = 0.0094 passes its limit of 0.0116. The update limit accounts for the subtraction.
- `residual_rel_l2` is 0.014. The ratio 0.014 / 0.0094 means the layer's update is about 1.5× the output residual at layer 0: the update partly cancels the embedding stream.
- The residual tap uses the bare 2^-7 limit with no allowance for that cancellation.

**6. Other signs that agree:**
- The router at layer 1 is close: logits rel-L2 0.0022, top-k overlap 99.2%.
- The head, fed the engine's layer-40 residual, gives KL 1.3e-4 and top-1 100%.
- (d) long (layer 2 only) passed.
- No row dominates the taps: row 0 carries 0.5% of the norm and the top five rows 4%, so there is no attention-sink row skewing rel-L2.

## What is not yet ruled out

- **A small systematic difference in layer 0's attention or hyper-connection path.** Examples: indexed attention at layer 0, a norm eps, RoPE, or the SwiGLU clamp. Any of these would show up as an `ffn_in` error of about 1% that, unlike BF16 noise, does not shrink when the trainer runs in f32. The captures cannot separate the two, because the fixer's run did not save the trainer's tensors.
- **Drift accumulated over many layers.** No current check runs the trainer chained from the embedding. That drift is the quantity that would bias training: the core entry at layer 11 and the head are fed trainer activations, not engine ones. The head check uses the engine's layer-40 residual, so it does not cover this.

## Smallest fix (the PM or fixer applies it; I have not relaxed the gate)

**1. Isolate before relaxing.** Add `--isolate-mlp` to `m350_parity.py compare`. It feeds the engine's `ffn_in_norm.{i}` tap into the trainer's MLP and `post_mlp_layernorm`, and compares the result with `mlp_out.{i}` at 2^-7. Also add a `--layers` filter and a `--dtype float32` option for dense layers. This is roughly 30-40 lines.
   - If the isolated `mlp_out` is ≤ 0.0078 at layers 0, 1, 2 and 11, the MLP and MoE match. The chained 1.8-3.0% is then the attention error carried through the MLP's gain of about 3.
   - Layer 0 in f32 against BF16 shows whether the 1.0% `ffn_in` comes from BF16 arithmetic. If f32's distance to the engine falls well below BF16's, it is precision. If it stays at about 1%, look for a real difference in layer 0's attention or hyper-connection path.
2. **If precision is confirmed, use this justified per-layer limit.** For the chained per-layer taps (`resid`, `ffn_in`, `mlp_out`), use
   `limit_i = max(2^-7, 2 × floor_i, 2 × selffloor_i)`,
   where `selffloor_i` is the rel-L2 between the trainer's BF16 and f32 outputs for that layer, from the same engine input. This is the same "twice your own floor" rule the update limit already follows. It is the only per-layer floor available where `EXL3I_MOE_MODE` touches nothing, which is layer 0 and layer 1 before the MoE. Keep the isolated MLP check at 2^-7, and use the update limit for the residual, as for the attention update.
3. **Fix the depth looseness at the same time.** Keep the engine's int8-vs-f16 floor for end-to-end checks only: head KL, and a chained run. Add `--chained`, which uses the per-layer loader but does not reset `hidden` to the engine's input. This measures drift at layer 11 and the head against the int8-vs-f16 floor, which is accumulated in the same way, so the comparison is fair.

## GPU check to confirm (one lane slot, HIP 0, PM's go)

| step | what | time |
|---|---|---|
| a | `--isolate-mlp --layers 0,1,2,11`, BF16 | ~3 min (d-short took 2.5 min for all 42 layers including load) |
| b | layers 0-1 with the trainer in f32: dense layer 0, and attention, Engram and `ffn_in` at layer 1; layer 1's MoE stays BF16 because Triton is BF16-only | ~3 min |
| c | `--chained` short capture: drift at layers 11 and 41 and head KL against the end-to-end floor | ~3-4 min |

About 10 minutes of GPU in total, after a fixer change of roughly 1 hour. If the GPU lane stays busy, step (b) for layer 0 alone can run on CPU, since that layer is dense and needs no Triton. It would take an estimated 2-5 minutes in the CPU-heavy lane.
