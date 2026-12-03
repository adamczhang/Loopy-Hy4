# Stock Radiance v2.4.1 (ABI 46) Feature Parity Matrix

This document tracks feature parity between unmodified stock Radiance `v2.4.1` (Plugin ABI 46) and the out-of-tree plugins in `radiance-exl3-oot`.

Legend:
- `YES`: Supported and verified in `exl3-2.4.1-r3`.
- `NEXT`: Tracked for a post-`r3` release.
- `CORE`: Requires upstream Radiance core support (no ABI 46 plugin hook in stock `v2.4.1`).
- `N/A`: Feature does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.4.1` Feature | ABI 46 Hook / CLI Flag | `qwen35_exl3` | `qwen35moe_exl3` | `gemma4_exl3` | `bailing_exl3` | `nemotronh_exl3` | `hyv4flash` | `ricursive_exl3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism (TP1/2/4) | `--tp 1\|2\|4` | YES | YES | YES | YES | YES | YES | YES |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | YES | YES | YES | YES |
| ABI 46 Kernel Chaining | `chain_pays = RAD_CHAIN_ALWAYS` | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization (`i8` / `i4r`) | `--kv-cache-dtype` | YES | YES | YES | YES (`bf16`) | YES | YES (`bf16`) | YES |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | NEXT | NEXT | NEXT | NEXT | NEXT | YES | NEXT |
| Lossy TP All-Reduce Wire (`wht6`) | `--tp-wire wht6` (`geom_from`) | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode (`max_out_rows`) | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors (`HcProject`) | `control_vector_ok`, `--control-vector` | YES | YES | YES | YES | YES | YES | YES |
| GDN / SSM F16 State Cache | `state_f16_ok`, `--state-cache-dtype f16` | YES | YES | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` (`pf_weight`) | YES | YES | YES | NEXT | NEXT | YES | NEXT |
| Native Speculation (MTP / DFlash / DFly2) | `draft_depth`, `draft_depth_fixed` | YES | YES | YES | YES | YES | YES | N/A |
| Coupled Draft Sampling | `--draft-coupling on` | YES | YES | YES | NEXT | NEXT | YES | N/A |
| Short-Block Drafting Under Load | `--draft-short-from` | YES | YES | YES | N/A | N/A | YES | N/A |
| Tree Verification (`draft_tree`) | `tree_pays`, `--draft-tree` | YES | YES | YES | N/A | N/A | N/A | N/A |
| EXL3 Rerank at TP2 / TP4 | `exl3i_rerank` (`vocab_off`) | YES | YES | N/A | N/A | N/A | N/A | YES |
| Disk-Backed N-gram / Engram Tables | `--ngram-placement disk` (`RowScale`) | N/A | N/A | N/A | N/A | N/A | YES | N/A |
| Multimodal Towers (Vision / Audio) | `max_enc_patches`, `max_audio_frames` | YES | YES | YES | YES | YES (RADIO) | CORE (vis proc) | N/A |
| Runtime LoRA Adapters | `--lora` (`core/lora/lora.cpp`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) |

## 2. Kernel Plugin Parity (`exl3i`, `libr4d_hy4flash`, `libr4d_ricursive`)

| Kernel Capability | Stock `v2.4.1` Reference | OOT Status | Notes |
|---|---|---|---|
| EXL3-V3 Dense (`mad`, 1/8 steps) | `plugin/exl3i` | YES | Includes AQ v6 (`exl3i_actq`), T2 prefill, A8 GEMM, byte-sum MAD GEMV |
| EXL3-V3 MoE (`gate_up`, `down`, `up`) | `plugin/exl3i` (`gate_up`/`down`) | YES | Extended with ungated `moe_exl3_up` (`relu2`), `SideOps` (`shared_side`), `TH_LOAD_NT`, EXL3 shared experts |
| ABI 46 Chaining (`rad_kernel_chain`) | `libr4d` (`r4dchain`) | YES | Automated `tools/chain_scalar_audit_oot.py --check` in `verify_oot.sh` covers `exl3i`, `libr4d_hy4flash`, and `libr4d_ricursive` (0 bad) |
| EXL3 Token Embeddings & Rerank | `embed_exl3i`, `embed_tq`, `exl3i_rerank` | YES | Chained decode/verify forms, `vocab_off` supported for TP2/TP4 |
| Hy4 Disk-Backed `embed_lookup_q` | `libavx` (scalar scale only) | YES | OOT host row in `libr4d_hy4flash` adds per-row `RowScale` + `O_DIRECT` / `pread` without touching stock core |
| Minimal Kernel Footprint | `libr4d_ricursive` (6 custom ops) | NEXT (`hy4flash`) | `libr4d_ricursive` is a strict delta plugin; `libr4d_hy4flash` remains self-contained in `r3` to preserve existing `kernels: "libr4d_hy4flash,libavx,exl3i"` configs |

## 3. Known Upstream Core Boundaries (Stock `v2.4.1`)

1. **Runtime LoRA on `exl3i_dense`:** Stock `core/lora/lora.cpp` binds `lora_shrink`/`lora_expand` only to `gemm_nt`, `gemm_nt_bias`, `gemm_nt_q`, and `gemm_nt_q_bias`. Plain BF16 projections (such as BF16 `shared_expert.down_proj` guarded by `rad_lora_source_targeted`) remain compatible, while LoRA directly on `exl3i_dense` weights requires an upstream `core/lora` update.
2. **Hy4 Vision Processor and Jinja `str.format()`:** Stock `v2.4.1` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 46 has no vision-processor plugin hook). Use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on unmodified stock `v2.4.1`.
