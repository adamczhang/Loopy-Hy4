# Web facts for the trainer scout (desk research, 2026-12-02)

All facts were read on 2026-12-02 unless noted. "Not found" means it was looked for and not seen.
Tool notes: `gh` hung on auth in this environment (killed after 2 min), so GitHub was read through the public
REST API with `curl` (unauthenticated, so code search was not available). `pip` is not installed for the system
Python, so PyPI versions came from the PyPI JSON API. Nothing was installed. Only small files were downloaded
(configs, index JSON, README, one 1,813-line modeling file) to the session scratchpad.

## 1. transformers PR #50903 (Hy4-flash, `hy_v4_flash`)

- **State: OPEN, not merged.** Title "Add Hy4-flash (`hy_v4_flash`)", author ManaEstras, created 2026-11-18, last
  updated 2026-12-01, 6 commits, +4,337/-3, 21 files. Source: https://api.github.com/repos/huggingface/transformers/pulls/50903 (read 2026-12-02)
- **Release: no release includes it.** Latest release is v5.25.0 (2026-12-01); its notes mention hy_v4 and hy_v4_vl
  fixes (e.g. #50589 interleaved RoPE for hy_v4, #51389 HY-V4-VL), not hy_v4_flash. The docs page
  `main/en/model_doc/hy_v4_flash` returns 404. Sources: https://api.github.com/repos/huggingface/transformers/releases ,
  https://github.com/huggingface/transformers/releases/tag/v5.25.0 , https://huggingface.co/docs/transformers/main/en/model_doc/hy_v4_flash (read 2026-12-02)
- Model card and finetune README both say to install from the PR head:
  `pip install "transformers @ git+https://github.com/huggingface/transformers.git@refs/pull/50903/head"`.
  Source: https://huggingface.co/tencent/Hy4-flash/blob/main/finetune/README.md (read 2026-12-02)
- Maintainer status: vasqu (2026-11-25): "Will try to go over the PR tomorrow, I'm kind of trying to redesign the
  indexer so custom model specific stuff is much more cleaner, see #51202" — so the indexer code may change before merge.
  Source: https://github.com/huggingface/transformers/pull/50903 (comments via api.github.com/repos/huggingface/transformers/issues/50903/comments, read 2026-12-02)
- **model_type `hy_v4_flash`** (not hy_v4 / hunyuan_v4; it builds on `hy_v4` and `hy_v4_vl`, which are on main).
  **Classes:** `HYV4FlashConfig`, `HYV4FlashTextConfig`, `HYV4FlashProcessor`, `HYV4FlashTextModel`, `HYV4FlashModel`,
  `HYV4FlashForConditionalGeneration` (plus internal `HYV4FlashDecoderLayer`, `HYV4FlashExperts`, `HYV4FlashMoE`,
  `HYV4FlashTopkRouter`, `HYV4FlashCompressedIndexer`, `HYV4FlashAttention`, `HYV4FlashEngramLayer`,
  `HYV4FlashEngramEmbedding`, `HYV4FlashHyperConnection`, `HYV4FlashHyperHead`). The checkpoint's own config
  says `architectures: ["HYV4FlashForCausalLM"]` (text config). Sources: PR files + docs/source/en/model_doc/hy_v4_flash.md at head 0522432a (read 2026-12-02)
- **Files added:** `src/transformers/models/hy_v4_flash/{__init__,configuration_hy_v4_flash,modeling_hy_v4_flash (1,813 lines),
  modular_hy_v4_flash (1,194),processing_hy_v4_flash}.py`, tests `tests/models/hy_v4_flash/test_modeling_hy_v4_flash.py`,
  `test_processing_hy_v4_flash.py`, doc page `docs/source/en/model_doc/hy_v4_flash.md`. Modified: `conversion_mapping.py`
  (weight renames), `integrations/finegrained_fp8.py`, auto mappings, `hy_v4_vl` modeling/modular.
  Source: https://api.github.com/repos/huggingface/transformers/pulls/50903/files (read 2026-12-02)
- **FP8 checkpoint:** the PR changes one line in `integrations/finegrained_fp8.py` so the FP8 experts module uses
  `moe_hidden_size` (latent width 1536) instead of `hidden_size` — added after vasqu asked "hmm does this work with fp8?
  i doubt it". The PR body's verification section covers only `tencent/Hy4-flash` (BF16); it never mentions FP8 or
  `Hy4-flash-FP8`. So: FP8 loading is intended through the existing FineGrainedFP8 path (block 128x128), but **a
  tested load of tencent/Hy4-flash-FP8 is not stated** (not found). Sources: PR files patch; review comment by vasqu 2026-11-23 (read 2026-12-02)
- **Engram FP8:** modeling has `_fp8_round_trip` (per-vector e4m3 quantize/dequantize with straight-through
  `x + (q - x).detach()`), used when `engram_fp8_embedding` is true; its docstring says `FineGrainedFP8Config`
  (`FP8Embedding`) does not apply to Engram. Released config has `engram_fp8_embedding: false`. Source: modeling_hy_v4_flash.py lines 690-700, 784 (read 2026-12-02)
- **DSA / sparse attention: implemented** as `HYV4FlashCompressedIndexer` ("Compressed Lightning Indexer": pools every
  4 tokens into a gated group key, keeps top groups; 30 sliding-window layers (window 512, 64 heads) + 12 sparse layers
  (32 heads)). Config key `deepseek_sparse_attention` is remapped to `indexed_attention`. Below `index_topk` tokens it
  attends densely. Known limitation: left padding shifts group boundaries (`test_left_padding_compatibility` skipped);
  a review found StaticCache recalled wrong groups (marked resolved in b865850). Sources: PR body; doc page usage tips; review comments (read 2026-12-02)
- **Engram: implemented** (`HYV4FlashEngramLayer`, 2- and 3-gram hashed lookups, 8 heads per order, 4 layers). Hash
  multipliers are regenerated from the stored seed with NumPy in `_init_weights`. Doc: "Each Engram embedding table is
  ~32 GB in bf16. Under `device_map="auto"`, tables that do not fit on a GPU are left on CPU via `_no_placement_params`,
  and only the looked-up rows are transferred." Source: doc page hy_v4_flash.md lines 97-103 (read 2026-12-02)
- **MoE:** `HYV4FlashExperts` stores fused `gate_up_proj [E, 2I, H_lat]` / `down_proj [E, H_lat, I]` and is decorated
  `@use_experts_implementation` (the transformers mechanism that lets the experts run as eager loop or grouped/batched mm);
  default forward is an eager per-expert loop. Released config has `use_grouped_mm: false`. Tensor+expert parallel
  verified with `DistributedConfig(tp_size=8, ep_size=8)`. Source: modeling lines 170-192; PR body (read 2026-12-02)
- **Hyper-connections: implemented** (`HYV4FlashHyperConnection`, `HYV4FlashHyperHead`, renamed to DSv4-style
  `attn_hc.fn/base/scale`; config `hc_mult: 4`, `enable_ihc: true`). Source: modeling; conversion_mapping patch (read 2026-12-02)
- **Training-related caveats:** `supports_gradient_checkpointing = True` and decoder layer is a `GradientCheckpointingLayer`;
  `_supports_flash_attn = False`, `_supports_sdpa = False`, `_supports_flex_attn = False` ("Combination of sinks and DSA
  disable anything but eager atm"); PR body: "Text attention is eager only". `_can_compile_fullgraph = True`.
  No "inference only" statement found. Parity: fp32 per-layer max abs diff 2.9e-6 vs internal reference, 391 tests pass;
  no `@slow` integration test yet. Open side issue #51446 on fp32→bf16 downcast of RoPE cos/sin at 1M context.
  Sources: modeling lines 955-975; PR body; comment by high-tech-system 2026-11-29 (read 2026-12-02)

## 2. Hugging Face repos tencent/Hy4-flash, -FP8, -base

Source for sizes: `https://huggingface.co/api/models/tencent/<repo>?blobs=true`, summing `siblings[].size` (read 2026-12-02).

| Repo | Files | Total (GB / GiB) | safetensors params by dtype | last modified |
|---|---|---|---|---|
| tencent/Hy4-flash-FP8 | 200 | 287.09 GB / 267.37 GiB | BF16 66.78B, F8_E4M3 153.47B, F32 8.7M, I32 0.48M (total 220.26B) | 2026-11-26 |
| tencent/Hy4-flash | 200 | 440.53 GB / 410.28 GiB | BF16 220.24B (total 220.25B) | 2026-11-26 |
| tencent/Hy4-flash-base | 191 | 438.84 GB / 408.70 GiB | BF16 219.40B (total 219.41B) | 2026-11-26 |

- **Licence:** `license: other`, `license_name: tencent-hy-license`, LICENSE file in repo (13,942 bytes). Same on all three.
  Source: https://huggingface.co/tencent/Hy4-flash/blob/main/README.md front matter (read 2026-12-02)
- **quantization_config (Hy4-flash-FP8 config.json):** `quant_method: "fp8"`, `fmt: "e4m3"`, `activation_scheme: "dynamic"`,
  `weight_block_size: [128, 128]`, `modules_to_not_convert`: 744 entries (lm_head, embed_tokens, hyper-connection
  `hc_fn` etc.). Weight scales are stored as `*.weight_scale_inv` (336 such tensors in the index). This is the
  DeepSeek-style fine-grained FP8 layout that transformers' FineGrainedFP8 path reads.
  Source: https://huggingface.co/tencent/Hy4-flash-FP8/raw/main/config.json and model.safetensors.index.json (read 2026-12-02)
- **Engram tables are NOT separate files by name, but each sits alone in its own shard:** the four
  `model.layers.{1,11,21,31}.engram_layer.multi_head_embedding.embedding.weight` tensors are in shards
  `model-00004/00003/00002/00001-of-00148.safetensors`, each 31.68 GB, in BOTH the BF16 and the FP8 repo (Engram is
  kept BF16 in the FP8 repo). Total Engram tables = 126.7 GB per repo. Other Engram tensors (key_projs, norms) are
  small and spread over other shards. Config: `engram_layer_ids [2,12,22,32]` (1-based; tensor names use 1,11,21,31),
  `engram_vocab_size [10312000, 10312000]`, `engram_n_embed_per_ngram 768`, `engram_max_ngram_size 3`.
  Source: model.safetensors.index.json of both repos + blobs sizes (read 2026-12-02)
- Model card: "220B total parameters (including 64B Engram parameters) with just 12B active parameters per token";
  table: Total excl. Engram/ViT/DFly2 155.5B; Engram 63.5B; ViT 0.43B; DFly2 0.85B; **Activated per token: Text 11.3B
  + Vision 0.43B**; context 1,048,576; 16 of 512 routed experts + 1 shared; 42 layers (1 dense + 41 MoE).
  Source: https://huggingface.co/tencent/Hy4-flash/blob/main/README.md lines 70-123 (read 2026-12-02)
- Key text config (BF16 repo): hidden 3072, 32 heads, MLA (q_lora 1024, kv_lora 512, qk_head 256 = 192 nope + 64 rope,
  v_head 256), moe_intermediate 1536, routed_expert_hidden 1536, n_routed 512, top-k 16, sigmoid router with expert
  bias, sliding_window 512, index_topk 2048, compress ratio 4, vocab 120,832, `swiglu_limit 10.0`, `sandwich_norm true`,
  `learnable_sink true`. FP8 repo config also carries `dfly_*` keys (DFly2 speculative draft layers, ignored by the PR).
  Source: Hy4-flash/raw/main/config.json (read 2026-12-02)
- **finetune/ folder** (present in Hy4-flash and Hy4-flash-FP8; not listed in Hy4-flash-base's non-shard files):
  - Hardware: "LoRA Fine-tuning: At least 4 machines with 32 GPUs (at least 96GB GPU memory per GPU, at least 2TB CPU
    memory per machine)." Full fine-tuning: same minimum. (Video/image and longer seq raise it.)
  - Frameworks: three paths — DeepSpeed native (HF Trainer; ZeRO-2/3 with/without offload configs), LLaMA-Factory
    (`hy_v4_patches.py`, `hy_v4_template.py`, `train_hy_v4.py`), ms-swift (`hy_v4_flash_swift_patches.py`). FSDP1
    FULL_SHARD recommended for LoRA (wrap class `HYV4FlashDecoderLayer`); ZeRO-3 + offload for full FT.
  - requirements.txt: `torch>=2.10.0, torchvision, torchaudio, tokenizers>=0.23.1,<0.24.0, accelerate>=1.11.0,
    peft>=0.18.1, deepspeed>=0.18.7, sentencepiece, protobuf, ninja, flash-attn, tensorboard`, plus transformers from PR #50903.
  - LoRA defaults: rank 64, alpha 128, dropout 0.05, **targets `q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj`**
    (MLA attention only, no experts), LR 2e-4 (full FT 1e-5), example cutoff_len 1024, `gradient_checkpointing` option,
    `flash_attn` option (LLM full FT default `disabled`, LLM LoRA `auto`).
  - Whether the scripts are meant to load the FP8 repo for training: not stated (not found).
  Sources: https://huggingface.co/tencent/Hy4-flash/blob/main/finetune/README.md lines 92-99, 150-162, 289-335;
  .../finetune/requirements.txt; .../finetune/llama_factory_support/hy_v4_flash_lora_sft.yaml (read 2026-12-02)

## 3. Public Hy4 loop adapter / Hy4 port of looped trainers

**Nothing found** (no Hy4 looped/recurrent-depth adapter or trainer port). Queries used (2026-12-02):
- HF models API `search=`: "Hy4 loop", "looped hy4", "Hy4 recurrent", "hy4-loop", "Looped-Hy4", "LoopedHy4",
  "looped-hy", "Hy4-Looped" → 0 results each. All 224 models matching "hy4" and 185 matching "hy_v4" filtered for
  loop/recur/ouro/huginn/depth → 0. HF spaces "hy4 loop", "looped hy4" → 0. (https://huggingface.co/api/models?search=...)
- HF "looped"/"loopedqwen" searches show only Qwen3.8 / Gemma / LFM loops, e.g. alesha-pro/Looped-Qwen3.8-Flash-Next
  (2026-12-01; code on github.com/alesha-pro/Strata branch `feat/looped-qwen4exp`, credits jasontitus/loopedqwen),
  WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3 (2026-12-02), sliderforthewin/Looped-Qwen3.8-Flash-Next.
  alesha-pro's only Hy4 repo is Hy4-flash-Uncensored-GGUF (2026-11-19, not looped).
- GitHub repo search (REST): "hy4 loop", "looped hy4", "hy4 looped", "hy4-flash loop", "hy4 recurrent", "hy_v4_flash",
  "hunyuan looped", "loopedqwen", "looped-qwen", "looped adapter", "looped trainer". Hy4 hits were only
  dg1kjd/sglang-sxm2 (SGLang for V100s, serves Hy4-flash and "SenseNova-Loop-9B"; not a Hy4 loop),
  markldn/llama.cpp-hy4-dfly, huzjie/screenforge (GUI agent). GitHub code search not run (needs auth; gh hung).
- jasontitus/loopedqwen-next: created 2026-12-01, **0 forks**, only branch `main`; README mentions only qwen4_exp/Qwen
  formats. jasontitus/loopedqwen: 25 forks, none named for Hy4. alesha-pro/Strata branches: feat/looped-qwen4exp,
  flash-next-s, main, qns-flash-next-s, rc/0.1.30 (no Hy4). Sources: https://api.github.com/repos/jasontitus/loopedqwen-next ,
  .../forks, https://api.github.com/repos/jasontitus/loopedqwen/forks , https://api.github.com/repos/alesha-pro/Strata/branches (read 2026-12-02)
- Adjacent, possibly useful: **markldn/looped-qwen38-amd** ("Running the looped Qwen3.8-Flash-Next adapter on AMD
  RDNA4 (HIP)", pushed 2026-12-02) and markldn/looped-qwen38-rocm (Looped Qwen3.8-27B T=4 on an R9700 with vLLM);
  bettercallcaleb/gguf-loopadapter; Wrapzii/looped-qwen-evals; yanghu819/loopbridge.
- Codeberg API returned HTTP 429 (rate-limited); a web search for Hy4 looped on GitHub/Codeberg/HF found nothing relevant.

## 4. PyTorch on ROCm for gfx1201 (R9700) with ROCm 10.2

- **ROCm 10.2.0 is released (2026-11-18)**; compatibility matrix lists Radeon AI PRO R9700 (gfx1201, RDNA 4), PyTorch
  2.15.0 / 2.14.0 / 2.13.0, PyTorch 2.15.0 with Python 3.14, 3.13, 3.12, 3.11; Ubuntu 26.04.1/24.04.5/22.04.5.
  Sources: https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html ,
  https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html (read 2026-12-02)
- **download.pytorch.org/whl/ stable ROCm indexes:** rocm7.0, 7.1, 7.14, 7.2, rocm10.0, rocm10.1 (plus older, rocm-preview).
  **No stable rocm10.2** (`/whl/rocm10.2/` → HTTP 403). `rocm10.1/torch/` has no ROCm torch wheels yet. Newest stable
  ROCm torch: **2.15.0+rocm10.0** (also 2.15.0+rocm7.14), tags cp311, cp312, cp313, **cp314, cp314t**, cp315, cp315t,
  manylinux_2_28_x86_64. rocm7.2 tops out at 2.14.1. PyPI torch latest = 2.15.0 (2026-10-28).
  Sources: https://download.pytorch.org/whl/ , https://download.pytorch.org/whl/rocm10.0/torch/ , https://pypi.org/pypi/torch/json (read 2026-12-02)
- **Nightly:** `whl/nightly/rocm10.2/` and `nightly/rocm10.1/` exist; newest `torch-2.17.0.dev20261202+rocm10.2`
  (84 wheels; cp311-cp315 incl. **cp314**, cp314t). Source: https://download.pytorch.org/whl/nightly/rocm10.2/torch/ (read 2026-12-02)
- PyTorch main CI builds ROCm **10.1 and 10.2** (`ROCM_ARCHES = ["10.1", "10.2"]`, from TheRock `rocm[libraries,device-all]==10.2.*`)
  with `PYTORCH_ROCM_ARCH` including **gfx1200;gfx1201**. Sources:
  https://github.com/pytorch/pytorch/blob/main/.github/scripts/generate_binary_build_matrix.py (line 49, 134-135),
  https://github.com/pytorch/pytorch/blob/main/.ci/docker/manywheel/build.sh (line 80) (read 2026-12-02)
- **repo.radeon.com/rocm/manylinux/:** highest `rocm-rel-7.2.4`; **no rocm-rel-10.x**. Torch wheels there:
  2.7.1, 2.10.0, 2.11.0 (+rocm7.2.4), tags cp310-cp313 only — **no cp314**. Source: https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/ (read 2026-12-02)
- **repo.amd.com/rocm/whl/gfx120X-all/** (TheRock per-arch index): torch up to **2.11.0+rocm7.13.0**, cp310-cp314
  (cp314 present), Linux and Windows. No 10.x there. Source: https://repo.amd.com/rocm/whl/gfx120X-all/torch/ (read 2026-12-02)
- **bitsandbytes:** PyPI latest 0.50.2 (2026-08-27). Docs (main) list PyPI ROCm builds whose targets include
  gfx1200/gfx1201 for ROCm 6.4.4, 7.0.2, 7.1.1, 7.2.4, 7.14.0 and **10.0.0** (Linux x86-64); "can be compiled from ROCm
  6.3 - ROCm 10.0.0". No ROCm 10.2 build listed. CMake default HIP arch list includes gfx1201. Whether 0.50.2 itself
  carries the 10.0.0 binary: not verified. Sources: https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx
  (lines 165-183), .../CMakeLists.txt line 270, https://pypi.org/pypi/bitsandbytes/json (read 2026-12-02)
- **FP8 matmul on gfx1201:** PyTorch PR #193831 (merged 2026-08-19) aligned `PLATFORM_SUPPORTS_FP8` with the kernel:
  "gfx120x (RDNA4) now requires ROCm 6.5, matching the OCP fp8 `ROCM_VERSION` checks in `ScaledBlas.cpp`" — i.e.
  `torch._scaled_mm` with OCP `float8_e4m3fn` is treated as supported on gfx120x. #199013 (closed 2026-11-01) fixed
  `_scaled_mm_v2` OpInfo failures on gfx1200/gfx1201 (MXFP8/NVFP4 samples wrongly sent to RDNA4; the kernel rejects MX
  on all ROCm). #196884: on ROCm hipBLASLt has all four layouts only for tensorwise scaling; "row-wise and block-wise stay
  TN-only". ROCm 10.2 release notes: the hipBLASLt FP8 additions named are for gfx1250; no gfx12/RDNA4 FP8 item found.
  Blockwise 128x128 FP8 GEMM on gfx1201 via hipBLASLt: not found. Community: vLLM forum post on enabling native FP8 WMMA
  on RDNA4 via Triton path; ROCm TransformerEngine #359 (FP8 autocast asserts gfx94x/gfx95x only on R9700, ROCm 7.0.2).
  Sources: https://github.com/pytorch/pytorch/pull/193831 , /pull/199013 , /pull/196884 ,
  https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900 ,
  https://github.com/ROCm/TransformerEngine/issues/359 (read 2026-12-02)
- **Known gfx1201 training issues (pytorch/pytorch):**
  - #204212 OPEN: `expandable_segments:True` silently overwrites live tensors after allocator churn on gfx1201
    (torch 2.14.1+rocm7.2); one-off NaN eval loss; clean without the setting. Links #195202, #192259, #187343, TheRock#9274.
  - #195202 closed 2026-10-27: on R9700, expandable_segments gives silent NaN in bf16 training (depthwise conv1d fallback).
  - #199265 closed 2026-10-05: LayerNorm/RMSNorm backward never wrote odd-indexed weight/bias grads on gfx1201 (M>=128),
    no NaN, loss still falls. (Fix version not checked; verify the installed torch includes it.)
  - #201476 closed 2026-10-28: SDPA memory-efficient backend wrong fp32 results on gfx1201 (default for fp32).
  - #207208 (closed 2026-12-01): Navi4 tolerance extended for mem-eff SDPA attn_mask grad test.
  Sources: https://github.com/pytorch/pytorch/issues/204212 , /195202 , /199265 , /201476 , /pull/207208 (read 2026-12-02)
- **Flash attention / AOTriton on gfx1201:** AOTriton ships gfx1201 FlyDSL ("flyc") forward kernels (PR #277,
  2026-11-19, per-arch packages for gfx950/gfx1201); PyTorch bumped to AOTriton 0.15b (#204115, closed 2026-11-12).
  Open: aotriton #290 gfx1201 FP32 attention 1.5-21x slower than math backend (step at head_dim > 256);
  #289 slow single-token decode; #288 asks to move gfx1200 out of the experimental list. ROCm 10.2 known issue: AOTriton
  backend slower on some Radeon GPUs (ComfyUI). Note Hy4-flash's PR is eager-attention only anyway.
  Sources: https://github.com/ROCm/aotriton/issues/290 , /289 , /288 , /pull/277 ; ROCm 10.2 release notes line 468 (read 2026-12-02)

## 5. H200 / MI300X peak throughput

- **NVIDIA H200 SXM:** BF16 Tensor Core 1,979 TFLOPS and FP8 3,958 TFLOPS, both footnoted "With sparsity" → **dense
  ~989.5 TFLOPS BF16, ~1,979 TFLOPS FP8**. 141 GB, 4.8 TB/s. H200 NVL: 1,671 / 3,341 (sparse) → ~835.5 / ~1,670.5 dense.
  Source: https://www.nvidia.com/en-us/data-center/h200/ (read 2026-12-02)
- **AMD MI300X:** peak theoretical **BF16 1,307.4 TFLOPS dense** (2,614.9 with sparsity), **FP8 2,614.9 TFLOPS dense**
  (5,229.8 with sparsity), 2,100 MHz boost, 750 W; ROCm docs: FP16/BF16 1.3 PF dense, FP8 2.6 PF dense. (Datasheet labels
  are inconsistent; footnotes give the dense reading.) Sources: https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html (page timed out; values via search snippet),
  https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf ,
  https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html (read 2026-12-02)
- **Measured achievable (AMD, Feb 2025):** MI300X max-achievable BF16 GEMM 708 TFLOPS (median clock 1207 MHz) and FP8
  1,273 TFLOPS (table; footnote says 1,223.6), 750 W, ~4096x4864x32896. MI325X: 843 BF16 / 1,519 FP8.
  Source: https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html (read 2026-12-02)
- An NVIDIA-published measured-achievable H200 GEMM figure: not found (only spec peaks).
