# Changelog

All notable changes to `radiance-exl3-oot` are documented in this file.

## Unreleased

- Planned for `exl3-2.4.1-r4`: continue `libr4d_hy4flash` delta pruning after config migration to explicit `libr4d` loading, plus additional stock `v2.4.1` parity items tracked in `docs/FEATURE_PARITY.md`.

## exl3-2.4.1-r3.1 (2026-12-02)

### Fixed
- **Stock `stilldeadcode/radiance:2.4.1` schema compatibility (Issue #1):** Removed the stray 10th `w2` operand from `router_sigmoid_topk_scatter` and the stray `chained` param from `rmsnorm_had_quant_i8g` in `libr4d_hy4flash` (matching stock `libr4d.so` and `libhalo.so` schemas, with `rmsnorm_had_quant_i8g` wired through standard ABI 46 `rad_kernel_chain`), and removed `RAD_INT("chained", 1)` from `hyv4flash_exl3` declarations. All 11 OOT plugins now load alongside all stock `stilldeadcode/radiance:2.4.1` plugins via `RADIANCE_HOME=/plugins:/opt/radiance/share/radiance` with `0` schema disagreements.
- **Docker overlay build on `stilldeadcode/radiance:2.4.1` (Issue #2):** Rewrote `Dockerfile.overlay` as a runtime-only overlay on top of `stilldeadcode/radiance:2.4.1` accepting either a prebuilt release `.tar.gz` or an unpacked plugin directory (`PLUGIN_SRC`), and fixed `ENV RADIANCE_HOME=/opt/radiance-exl3-home:/opt/radiance/share/radiance` so stock plugins are preserved. Added `Dockerfile.build` and `install.sh --no-stock-links` for source builds inside a Radiance SDK builder image.
- **Combined overlay verification gate:** Updated `tools/verify_oot.sh` to run `rad-info --plugins` against combined `RADIANCE_HOME=<oot>:<stock>` and diff `rad-schemas` against every stock kernel `.so` (including `libr4d.so`, `libhalo.so`, `libr3d.so`, `libref.so`, `libavx.so`, `glm.so`, and `spechub.so`).

### Docs
- Added the EXL3-first (`mad`) rationale and Model Support and Roadmap tables (Stable vs Work in Progress / Beta / Early Preview) in `README.md`.
- Marked `Ripple / Ricursive 65B` (`ricursive_exl3.so`, `libr4d_ricursive.so`) explicitly as Experimental / Early Preview (model in work).
- Linked `Ling 3.0 Flash Sante` to `https://huggingface.co/keptn/ling-3.0-flash-sante-exl3` and documented both Docker bind-mount and `Dockerfile.overlay` workflows.

## exl3-2.4.1-r3 (2026-12-02)

### Added
- `ricursive_exl3.so` and minimal delta kernel plugin `libr4d_ricursive.so` (`921 KB`, 6 custom ops) for Ripple-65B-Preview EXL3-V3 MoE, including `exl3quant` recipe `ripple-65b-preview` and `examples/ripple-65b-tp2.yaml`.
- 100% out-of-tree Hy4-flash `ngram-placement: disk` support in `libr4d_hy4flash.so` (`hy4_host_embed_lookup_q` + `rad_kernel_fetches_rows`): per-row `[n_vocab, 1]` FP8 E4M3 scales (`RowScale`), 8-way CLOCK row cache, `O_DIRECT`, and `io_uring` with automatic `pread` fallback on unmodified stock `radiance v2.4.1`.
- `control_vector_ok = 1` (`HcProject`, `--control-vector`) across all 7 EXL3 architecture plugins (`qwen35_exl3`, `qwen35moe_exl3`, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `hyv4flash`, `ricursive_exl3`).
- `qwen35_exl3` and `qwen35moe_exl3` stock `v2.4.1` parity: `state_f16_ok = 1` (`--state-cache-dtype f16`), `tree_pays = 1` (`--draft-tree`), `prefetch_beside` (`--weight-prefetch`), and TP2/TP4 `exl3i_rerank`.
- Automated ABI 46 chained scalar-load ISA audit (`tools/chain_scalar_audit_oot.py --check`) integrated into `tools/verify_oot.sh` covering `exl3i.so`, `libr4d_hy4flash.so`, and `libr4d_ricursive.so`.
- `docs/FEATURE_PARITY.md`, `docs/CLEANUP_AND_OWNERSHIP.md`, `examples/hy4-flash-tp4.yaml`, and `CHANGELOG.md`.

### Performance
- `MoeQEXL3` `SideOps` shared-arm overlap (`shared_side`) in `hyv4flash`: **+7.0% PP 9k** (`3,110.5` vs `2,905.9 tok/s` on 2x R9700 `m350`) with exact greedy parity.
- Hy4-flash `ngram-placement: disk` on unmodified stock `v2.4.1`: **-59.1 GiB host RAM** (`88.65 GiB -> 29.55 GiB`), **2.2x faster startup** (`348 s -> 156 s`), and `79.97 tok/s` warm decode (`-3.6%` vs RAM even from spinning HDD) with exact greedy parity.
- `libr4d_hy4flash`: hoisted `mla_sink` `rope_pos`, chained remaining decode rows, and added opt-in `R4D_NT_WEIGHTS` streaming loads.

### Fixed
- `hyv4flash` and `bailing_exl3`: cleanly refuse `i8` latent KV on stock ABI and report `enc_merge`.
- `ricursive_exl3` / `libr4d_ricursive`: scalar-fenced GPU kernel chaining and tightened DFlash2 metadata validation.
- `exl3i`, `exl3quant`, and packaging: P2 audit fixes, replaced `tmpnam` with `mkdtemp` in `exl3quant_test.cpp`, and required `libr4d_ricursive.so` under `EXPECT_HIP=1` in `tools/verify_oot.sh`.

### Verified
- Clean-room build against unmodified stock Radiance `v2.4.1` (ABI 46, `gfx1201`): `209/209` targets, `26/26` host unit and claim tests, `11/11` OOT plugins via `rad-info --plugins`, `rad-schemas` `240` shared / `0` disagree, `chain_scalar_audit_oot.py` `4,106` chained kernels / `0` bad, `8/8` isolated builds PASS.
- Live 2x R9700 parity on `hy4-flash-exl3-v3-m350.rad` (stock `v2.4.1`): `ram_side1 == ram_side0` exact, `disk_side1 == ram_side0` exact.

## exl3-2.4.1-r2 (2026-12-02)

### Added
- ABI 46 GPU kernel chaining (`rad_kernel_chain`, `r4dchain`) across all 9 `exl3i` device rows with `chain_pays = RAD_CHAIN_ALWAYS` in all EXL3 architecture plugins.
- Automatic `DFly2` depth-5 probing in `hyv4flash.so` and `--draft-coupling on` compatibility on stock `v2.4.1`.
- Non-temporal expert weight loads (`TH_LOAD_NT`) and 64-head prefill specialization in `exl3i`.

### Fixed
- Fixed duplicate `RAD_MAP_COPY` on `dfly.blk.0.attn_norm.weight` in `hyv4flash.cpp` when probing optional DFly2 weights.
- Fixed `bailing_exl3` KDA projection fusion and `exl3quant` recipe checks.

### Verified
- `186/186` build, all host and claim tests, `rad-schemas` `0` disagree, `7/7` isolated builds PASS.
- Live 2x and 4x R9700 BetterBench 0.6.1 on stock `v2.4.1` (`hy4-flash m410` TP4: `212.2 tok/s` combined decode / `4,582 tok/s` PP64k; `m350` TP2: `107.5 tok/s` combined decode / `3,347 tok/s` PP64k, `0` GPU faults).

## exl3-2.4.1-r1 (2026-12-01)

### Added
- Initial out-of-tree Plugin ABI 46 monorepo for unmodified stock Radiance `v2.4.1` (`exl3i.so`, `libr4d_hy4flash.so`, `exl3quant.so`, `qwen35_exl3.so`, `qwen35moe_exl3.so`, `gemma4_exl3.so`, `bailing_exl3.so`, `nemotronh_exl3.so`, `hyv4flash.so`).
- One-command `install.sh`, `Dockerfile.overlay`, `tools/verify_oot.sh`, `tools/package_release.sh`, and ready-to-use YAML serving configs under `examples/`.
