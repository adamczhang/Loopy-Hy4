# bailing_exl3

Output plugin: `architectures/bailing_exl3.so` (Plugin ABI 46, registers `(bailinghybrid, exl3)`).

Out-of-tree Radiance architecture plugin for Ling-3.0 and LingSante (`bailinghybrid`) EXL3-V3 containers.

## Architecture

- Hybrid trunk: 5 KDA linear-attention layers + 1 dense MLA layer per group (e.g. 42 layers: 35 KDA + 7 MLA).
- First `first_k_dense_replace` layers use dense `MlpEXL3`; remaining layers use expert-parallel `MoeQEXL3` (`moe_exl3_gate_up` / `moe_exl3_down`, SwiGLU limits, EXL3 or BF16 shared expert, `moe_scatter_inv`/`moe_gather_inv`, TP2/TP4 `sh_down_first`, TP1 `shared_one_external`).
- Fused KDA projections (`attn_qkvfg` 3-way, `attn_fg` 2-way, or unfused `attn_qkv` + `attn_forget` + `attn_gate`) with 3-plane `exl3i_actq` under `a8g128` and ABI 46 kernel chaining (`RAD_CHAIN_ALWAYS`).
- TP2-prime exact-wire `ar_rmsnorm` fusion across all six collective boundaries (81 trunk + 2 MTP fused collectives) with clean fallback on non-P2P, lossy wire, and AQ-active sites; deferred MoE residual adds across TP1/TP2/TP4.
- Conditional decompressed MLA prefill chain capped at 4 slots and 8192 rows (`shape_probe`-invariant op graph).
- Serial MTP draft head (`BailingMtpExl3`) with R16-safe `lm_head` (single-consumer `eh_proj` skips `Exl3Aq` to keep decode single-launch; `final_hidden` omitted when MTP is disabled).
- Full BF16 vision/video tower (`rad_block_bailing_vit.h`: `qwen3_moe_vit` + `linear_proj.{0,2}` for LingSante-3.1-air-VL, plus standard `VisionTower` when `out_hidden_size == hidden_size`).
- Supports multi-instance (`rad_arch_multi_instance == 1`), `shape_probe_ok == 1`, and TP 1/2/4.

## Building

Build from the monorepo root against an installed Radiance ABI 46 SDK prefix:

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF \
  -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_GEMMA4=OFF \
  -DEXL3_BUILD_BAILING=ON
cmake --build build-bailing
ctest --test-dir build-bailing -L host --output-on-failure
```
