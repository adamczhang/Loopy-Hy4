# ricursive_exl3 -- Ricursive (`RicursiveForCausalLM`) EXL3-V3 architecture plugin (ABI 46)

Output plugin: `architectures/ricursive_exl3.so` (Plugin ABI 46).

Serves `RicursiveForCausalLM` (`ricursiveAI/Ripple-65B-Preview`) and its `DFlash2DraftModel` drafter in BF16 and EXL3-V3 (`mad`) across TP1, TP2, and TP4:

- Claims `rad_arch_id() == "ricursive"`, `rad_arch_quant() == "exl3"`, `rad_arch_serves_imports() == 0`, and `rad_arch_multi_instance() == 1`.
- Scales `embed_lookup` by `embed_scale` (`1.0` when omitted or non-positive) before seeding `value_residual`.
- Runs 4 PeriNorm RMSNorm weights per layer (`wadd = 0.0`, `eps = 1e-6`), per-head Q/K RMSNorm, `valres_lerp` before `v_proj`, and 4:1 hybrid attention (`sliding_attention` with NeoX RoPE and `RAD_KV_WINDOW` vs `full_attention` NoPE with `RAD_KV_FULL`).
- Enforces `gate_full_precision = true` on `attn_gate` (`sigmoid_mul` via `Exl3Aq` or `act_mul` / `sigmoid` + `mul`) and clamps MLP activations via `swiglu_clamped` (`ffn_clamp_threshold = 20.0`) without `Exl3Aq` `silu_mul` bypass.
- Supports the 5-layer `DFlash2DraftModel` drafter (`dflash2_ricursive.h`) with 4-tap grouped convolution (`taps = 4`, `group_size = 16`), 4 sliding + 1 full NoPE drafter layers in a dedicated `RAD_KV_FULL` KV group (`window = 0`), `block_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, and drafter query `embed_scale = 1.0`.

## Build and test

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/radiance-install \
  -DEXL3_BUILD_HIP=OFF -DEXL3_BUILD_RICURSIVE=ON
cmake --build build-ricursive -j
ctest --test-dir build-ricursive -R ricursive_exl3 --output-on-failure
```
