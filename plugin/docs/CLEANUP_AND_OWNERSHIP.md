# Legacy Debt Cleanup and Long-Term Ownership Plan

This document audits legacy baggage across `radiance-exl3-oot` and defines the long-term maintenance plan for `exl3i`, shared MoE blocks, and architecture plugins.

## 1. `plugins/libr4d_hy4flash`: Pruning Duplicated Stock `libr4d.so` Units

### Current State (Measured on `v2.4.1`)
- `plugins/libr4d_hy4flash/` contains **53 `.hip` files** (74,151 LOC) and produces a **114 MB** `libr4d_hy4flash.so`.
- Of its **160 registered ops**, **124 ops already exist in stock `libr4d.so`**.
- Only **36 ops** are unique to Hy4-flash:
  `ar_rmsnorm_ihc_junction`, `attn_kv_sink`, `cast_row_topk`, `dequant`, `dfly_sel`, `dsa_query_i8`, `engram_gate`, `engram_ids`, `engram_norm`, `gate_mul`, `gemm_nt_q_dual`, `grid_embed_sf`, `had_quant_act_fp8`, `hc_add`, `hc_cast_add`, `hc_cast_route`, `hy4_kv_store`, `hy4_kv_store_streamed`, `hy4_qsa_select`, `idx_pool_gated`, `idx_pool_gated_fp8`, `idx_pool_gated_i8`, `idx_score`, `ihc_post`, `ihc_pre`, `mla_attn_paged_sink`, `mla_attn_sel_sink`, `mla_expand_gate`, `mla_expand_gate_had_quant_i8g`, `mla_kv_split`, `mla_project_kv`, `mla_row_norm_rope_store`, `moe_gather_inv_i8g`, `qsa_work_pool_tail`, `rmsnorm_ihc_junction`, `swiglu_clamped_had_quant_i8g`.
- **12 `.hip` units are byte-for-byte identical to stock `libr4d`:**
  `r4d_ar_gather_Nrank.hip`, `r4d_ar_ln_had_quant_i8.hip`, `r4d_ar_oneshot_2rank_wht6.hip`, `r4d_ar_oneshot_Nrank_exact.hip`, `r4d_ar_twoshot_Nrank_ti8.hip`, `r4d_gemm_bf16_nt_m16.hip`, `r4d_gemm_iqr_p1.hip`, `r4d_gemm_iqr_p2.hip`, `r4d_gemm_iqr_p3.hip`, `r4d_keyed.hip`, `r4d_prefetch.hip`, `r4d_sample_ngram_f32.hip`.
- Large non-EXL3 units carried over from Code000's full fork (`r4d_moe_iqr.hip`, `r4d_gemm_iqr*.hip`, `r4d_gram_accum_fp8.hip`, `r4d_sample_*.hip`, standard `r4d_ar_*`) inflate build time and tarball size without serving any Hy4 EXL3-V3 op that stock `libr4d.so` does not already serve.

### Safe Cleanup Roadmap (Follows `plugins/libr4d_ricursive/` Pattern)
- **Migration prerequisite (why `libr4d_hy4flash` stays self-contained in `r3`):** Existing `r1`/`r2` Hy4 configs specify `kernels: "libr4d_hy4flash,libavx,exl3i"` without listing stock `libr4d`. Removing standard ops from `libr4d_hy4flash.so` requires users to load stock `libr4d` alongside it (`kernels: "libr4d_hy4flash,libr4d,libavx,exl3i"`). Keep `r3` backward-compatible and switch configs first before pruning in a subsequent release.
1. **Phase A (Zero-risk removal once `libr4d` is in Hy4 configs):** Drop the 12 byte-identical stock units plus `r4d_moe_iqr.hip`, `r4d_gemm_iqr.hip`, `r4d_gram_accum_fp8.hip`, and `r4d_sample_*.hip` (removing their row entries from `r4d_rows.cpp` and `r4d_iqr_layout.cpp` where unreferenced). Verify with `rad-schemas` against stock `libr4d.so` + live Hy4 EXL3-V3 TP2/TP4 parity (`greedy_exact=True`).
2. **Phase B (Strict delta plugin):** Reduce `libr4d_hy4flash.so` to ONLY the 36 Hy4-unique ops plus genuinely modified Hy4 rows (`r4d_mla_sink.hip`, `r4d_dsa.hip`, `r4d_qsa_*.hip`, `r4d_kv_resolve.hip`, `r4d_engram_bf16.hip`, `r4d_ihc_bf16.hip`, `r4d_dfly.hip`, `r4d_ar_ihc_junction.hip`, and OOT `embed_lookup_q` `RowScale`). Target size: under 25 MB, cutting full OOT build time roughly in half.

## 2. `plugins/hyv4flash_exl3` -> Clean EXL3-Native `hy4_exl3` Ownership

### Current State
- `plugins/hyv4flash_exl3` (7,431 LOC) is a direct port of Code000's multi-format `hyv4flash` (BF16, FP8, IQ8R, IQR trellis, calibration hooks in `hyv4flash_calib.h`) with EXL3-V3 added in `hyv4flash_moe.h` and `hyv4flash_common.h`.
- It currently exports `(hyv4flash, "")` so it claims `HYV4FlashForConditionalGeneration` / `HYV4FlashForCausalLM` containers on stock `v2.4.1` (which ships no built-in `hyv4flash`).

### Ownership Plan
1. Keep `(hyv4flash, "")` compatibility on stock `v2.4.1` while stock core has no built-in `hyv4flash`, so all existing `hy4-flash-exl3-v3-*.rad` containers continue to load without changes.
2. Once upstream Radiance merges stock `hyv4flash` (BF16/IQR/FP8), register our plugin specifically as `(hyv4flash, exl3)` (`hy4_exl3.so`) so stock BF16/IQR and OOT EXL3 coexist cleanly without shadowing.
3. Strip unused calibration (`hyv4flash_calib.h`), IQ8R/IQR-only branches, and legacy fork comments after confirming every Hy4 EXL3-V3 linear (dense trunk, DFly2, Engram, MoE) uses `exl3i` / `MoeQEXL3` cleanly.

## 3. Long-Term Ownership of `plugins/exl3i` and Shared MoEs (`common/exl3_arch`)

Because `exl3i` (`mad` codebook, 1/8-step fractional rates, AQ v6, MoE `gate_up`/`down`/`up`, ABI 46 kernel chaining) is our long-term core asset:
1. **Single source of truth for MoE blocks:** All routed EXL3 MoE architectures (`qwen35moe_exl3`, `bailing_exl3`, `nemotronh_exl3`, `hyv4flash`) share `common/exl3_arch/rad_block_moe_q_exl3.h` and `common/exl3_arch/exl3_dense_op.h`. Keep `gemma4_exl3` aligned as `MoeQEXL3` gains features (`SideOps` / `shared_side`, EXL3 shared experts, `TH_LOAD_NT`, units reuse).
2. **Mandatory ABI 46 Chaining Gate (Enforced in `r3`):** Every `exl3i` and custom kernel change MUST pass `tools/chain_scalar_audit_oot.py --check` (`0` scalar loads behind acquire, `0` new `v_cmpx_eq_u64` waterfall loops, `0` register spills) wired directly into `tools/verify_oot.sh`, plus host and GPU ctests before merge.
3. **Zero Silent Test Gaps:** `plugins/exl3quant/tests/exl3quant_test.cpp` uses `mkdtemp` (legacy `tmpnam` removed in `r3`), host `dlopen` claim tests assert every `probe()` capability (`shape_probe_ok`, `chain_pays`, `control_vector_ok`, `draft_depth`), and `tools/test_exl3_recipe_check.py` runs under `tools/verify_oot.sh`.
