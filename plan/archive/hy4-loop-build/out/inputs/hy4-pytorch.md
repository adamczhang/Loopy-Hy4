# Hy4 in PyTorch: PR 50903, the FP8 checkpoint, memory and step time

trainer-scout, 2026-12-02. Facts with web sources are in `web-facts.md`. Arithmetic is in `calc.py` / `calc.out`.
Everything marked *estimate* is one.

## 1. transformers PR 50903 and the checkpoints

**PR 50903 status (GitHub API, read 2026-12-02):**
- **Open, not merged, and in no release.** The newest release is transformers v5.25.0 (2026-12-01), and its notes cover
  `hy_v4`/`hy_v4_vl`, not `hy_v4_flash`. Tencent's model card says to install from the PR head
  (`transformers @ git+...@refs/pull/50903/head`).
- A maintainer is redesigning the indexer (#51202), so the indexer code may change before merge.
- The PR adds `models/hy_v4_flash/modeling_hy_v4_flash.py` (+4,337 lines, 21 files). Classes:
  `HYV4FlashForConditionalGeneration`, `HYV4FlashModel`, `HYV4FlashTextModel`, `HYV4FlashDecoderLayer`,
  `HYV4FlashExperts`/`MoE`/`TopkRouter`, `HYV4FlashCompressedIndexer`, `HYV4FlashAttention`,
  `HYV4FlashEngramLayer`/`Embedding`, `HYV4FlashHyperConnection`/`HyperHead`.
- Full forward: DSA indexer (dense below `index_topk`), Engram (hashed 2/3-gram lookups; tables can stay on CPU with
  only the looked-up rows moved), iHC hyper-connections, MoE.
- Parity with Tencent's reference: fp32 per-layer max abs diff 2.9e-6.

**What matters for training:**
- `supports_gradient_checkpointing = True`, and decoder layers are `GradientCheckpointingLayer`.
- **Attention is eager only** (`_supports_sdpa/flash/flex = False`, "sinks and DSA disable anything but eager"). Eager
  attention materialises an S×S score matrix per head. At 2k tokens with 64 heads that is about 1.6 GB per document
  per layer in recompute (64 × 2048² × ~6 B for bf16 scores + fp32 softmax). We either batch documents as [B, 2048]
  and take a ~6 GB peak at 4 documents, or write a sink-aware SDPA. The sink can be emulated as one extra key with a
  zero value and logit = sink; that is +100-150 lines in the port.
- **Experts default to an eager per-expert loop** (`use_grouped_mm: false`, `@use_experts_implementation`). The port
  replaces it with loopedqwen's frozen grouped Triton function anyway.
- **FP8 loading is meant to go through transformers' FineGrainedFP8 path** (128×128 blocks; the PR changes one line for
  the experts' narrower width). **No tested load of `Hy4-flash-FP8` is stated.** FineGrainedFP8 linears are an
  inference path. For dX through frozen non-routed FP8 linears, the port adds a small autograd wrapper (dequantise
  tile → bf16 matmul, ~60-100 lines) or dequantises non-routed weights to bf16 at load (+4 GB).

**Checkpoints (HF API, read 2026-12-02):**

| Repo | Size | Contents |
|---|---|---|
| `tencent/Hy4-flash-FP8` | **287.1 GB** (267.4 GiB), 148 shards | F8_E4M3 153.5B (routed experts + most linears), BF16 66.8B. `quant_method fp8`, `fmt e4m3` (OCP), dynamic activations, 128×128 blocks |
| `tencent/Hy4-flash` (bf16) | 440.5 GB | - |
| `tencent/Hy4-flash-base` | 438.8 GB | - |

- **The four Engram tables stay BF16 in the FP8 repo**, at 31.68 GB each (126.7 GB in all), each alone in its own shard.
- Active parameters per token (model card): text 11.3B. My count from config shapes is 11.5B.

So the PyTorch forward reads the FP8 checkpoint in principle. Its experts run on our Triton FP8 grouped kernel
(CUDA, and Triton on ROCm). Its non-routed FP8 linears need the small wrapper above. Attention is eager. **bf16 size
without Engram/vision ≈ 311 GB** (FEASIBILITY), and the bf16 repo is 441 GB.

Tencent's own `finetune/` targets (LoRA rank 64 on `q_a,q_b,kv_a,kv_b,o_proj`, FSDP/DeepSpeed) require "at least 4
machines with 32 GPUs (≥ 96 GB)" for a whole-model LoRA. The loop trainer avoids that by freezing everything,
caching the prelude and loading only L14-41.

## 2. Shapes used (tencent/Hy4-flash `config.json`, `text_config`, read 2026-12-02)

`model_type hy_v4_flash`, 42 layers (12 `deepseek_sparse_attention`, 30 `sliding_attention`, window 512), hidden
3072, `hc_mult 4` (iHC), MLA `q_lora_rank 1024`, `kv_lora_rank 512`, qk nope/rope 192/64, v 256, 32 heads on DSA layers
and 64 on SWA layers, `gated_mla` elementwise, learnable sinks. MoE: 512 routed experts top-16 in a 1536 latent
(`routed_expert_hidden_size 1536`, `moe_intermediate_size 1536`), 1 shared expert, sigmoid router with expert bias,
`routed_scaling_factor 3.998`, `swiglu_limit 10`, layer 0 dense (13,824). Engram at `engram_layer_ids [2,12,22,32]`
(2-gram and 3-gram, 8 heads, 768 values per n-gram, ~10.3M rows per head table). DSA index top-k 2,048, so attention
is **dense at ≤ 2,048 tokens**. `enable_lm_head_fp32`, vocab 120,832. The architecture is multimodal
(`HYV4FlashForConditionalGeneration`); the trainer uses the text model only.

Derived (*estimate*, `calc.out`): active per token **~11.5B** (sliding layer 275M, sparse layer 212M, embed+head
0.74B). Routed total 148.6B and non-routed 5.95B, which matches FEASIBILITY 2.1's 155.5B. Prelude L0-13 3.53B
active, core L14-25 3.11B, coda L26-41 4.15B, head 0.37B.

## 3. Memory per training step (*estimate*)

Setup: prelude L0-13 cached as anchors, Engram lookups for HF layers 22/32 precomputed (trainer.md §2), core L14-25 +
coda L26-41 resident and frozen, adapter 69M trained, T ∈ {2,3}, 2k documents packed, per-layer checkpointing.

| Item | GB |
|---|---|
| Routed experts L14-41, FP8 (28 × 512 × 7.08M) | 101.5 |
| (same at int4, group 128) | (53.8) |
| Non-routed weights L14-41: bf16 / FP8 | 8.2 / 4.1 |
| `lm_head` fp32 | 1.5 |
| Adapter + grads + AdamW states (69M × 16 B) | 1.1 |
| Saved activations (52 stream boundaries × 24.6 KB = 1.28 MB/token at T=3): 8k / 16k / 24k tokens per microbatch | 10.5 / 20.9 / 31.4 |
| In-layer recompute peak (MoE rows + attention): 8k / 16k / 24k | 3.2 / 6.4 / 9.7 |
| Extra for **eager** attention (S×S scores, 64 heads, [B, 2048] batches): 4 / 8 / 12 docs | +6.4 / +12.9 / +19.3 (0 with a sink-aware SDPA) |
| Chunked head CE/KL (Jason: 1,024-token chunks) | 1.5 |
| Runtime context + allocator slack | ~6-8 |

| Card | Fits? (*estimate*) |
|---|---|
| **1× H200, 141 GB** | **Yes, tightly:** FP8 experts + FP8 non-routed + 8k-token microbatch ≈ 101.5 + 4.1 + 1.5 + 1.1 + 10.5 + 3.2 + 1.5 + 7 ≈ **130 GB**, or **~137 GB with the PR's eager attention**. That is too tight, so write the sink-aware SDPA or drop to 4k microbatches. Use grad-accum 4-6 for 32-49k tokens/step. At 16k microbatch with bf16 non-routed it is ≈ 149 GB: **no**. Engram tables cannot also be on the card: they are BF16 even in the FP8 repo, 2 × 31.7 GB for layers 22/32. Precompute the lookups, or leave the tables on CPU as the PR allows |
| **1× MI300X, 192 GB** | **Yes, comfortably:** 16-24k microbatch ≈ 150-165 GB. MI300X peak is 1,307 TFLOPS bf16 dense, and AMD measured 708 achieved (web-facts §5). Caveat: MI300X FP8 is `e4m3fnuz`, while the checkpoint is OCP `e4m3fn`. The Triton dequant must convert (exponent-bias shift) or the weights must be converted at load. That is unproven code; MI325X/MI355X behave the same way (MI355X supports OCP FP8) |
| **1× 96 GB (RTX PRO 6000)** | **No** with FP8 experts (101.5 GB > 96). Options: int4 experts (53.8 GB, needs our own Triton int4 kernel and a requantised base), streaming experts from pinned host RAM per layer (FP8 3.6 GB/layer at ~50 GB/s PCIe 5 ≈ 72 ms per layer visit; Jason did this for DS4.1), or **2× 96 GB** in a pipeline split (Jason's RLVR layout), which fits FP8 |

The prelude-cache trick (FEASIBILITY 3b) saves L0-13: 47 GB of FP8 experts + the Engram tables for layers 2/12, and
7.1 GFLOP/token per step. Without it a single H200 cannot hold the model.

## 4. Step time from first principles (*estimate*)

FLOPs per trained token, 2 per multiply-add. The base is frozen, so backward needs dX only (2×), not dW.
Per-layer checkpointing adds one recomputed forward (2×). A grad-carrying layer costs 6 × params; a no-grad layer
costs 2 × params.

```
pass 0 core, no grad            2 × 3.11B           =  6.2 G
online teacher coda + head      2 × (4.15 + 0.37)B  =  9.0 G
each extra pass, with grad      6 × 3.11B           = 18.7 G
student coda + head, with grad  6 × 4.52B           = 27.1 G
attention scores/values at 2k   +6% (≈30 MFLOP per layer per token vs 550 MFLOP of matmul)
T=2: 64.8 G   T=3: 84.6 G   50/50 mix: 74.7 GFLOP/token
```

Step time = tokens/step × 74.7 GFLOP ÷ achieved FLOP/s. H200 peak bf16 dense is 989 TFLOPS (NVIDIA spec; experts are
dequantised to bf16 tiles, so no FP8 math).

| Achieved (MFU) | 49,152 tok/step (Jason default) | 32,768 tok/step (pilot, 8k × 4) | 1,200 steps × 49k | 100 pilot steps |
|---|---|---|---|---|
| 3.3% = 33 TFLOP/s (QFN-calibrated, below) | 112 s | 75 s | **37.5 h** | 125 min |
| 10% = 99 TFLOP/s | 37 s | 25 s | 12.4 h | 41 min |
| 25% = 247 TFLOP/s | 15 s | 10 s | 4.9 h | 16 min |

**Calibration from a measured QFN run:** Jason's Option-2 merge ran 24 steps × 2 × 8,192 tokens in ~14 min on 2×
RTX PRO 6000. That is ≥ 468 tok/s. QFN at about 100M active per layer, with a 16-layer core and coda and a 0.64B
head, works out to 35.5 GFLOP/token by the same formula, so it achieved **≥ 16.6 TFLOP/s**. That is about 3.3% of an
assumed 500 TFLOPS bf16 dense for one active card in the pipeline. The 500 figure was not verified, and the wall time
includes evals, so this is a lower bound. Jason's H200 pre-flight floor (180 tok/s at T=3) is a gate, not a
measurement.

**Comparison with FEASIBILITY's 40-100 H200-hours for 1,200 steps:** at Jason's 49k tokens/step, the arithmetic gives
**5-38 H200-hours**. FEASIBILITY's figure sits at or above the pessimistic end, which is the QFN-calibrated 3.3%. It
is reachable only if MFU stays at about 1-3%, or if steps carry about 2× more tokens. alesha's tokens per step are not
published. My central *estimate* is **10% MFU, about 37 s per 49k-token step, about 12 h for 1,200 steps**, plus
setup and evals. Treat 38 h as the planning ceiling until the pilot measures it.

**Pilot (*estimate*):** 100 steps × 32k tokens = **16-125 min of training**, plus fixed costs:
- FP8 weights download: 287 GB at ~0.5-1 GB/s, ~5-10 min (longer on slow hosts).
- Load: ~5 min.
- Anchor + Engram cache, 3.3M tokens: ~5-10 min.
- Pre-flight gate: 5 min.
- Held-out NLL evals at T=1/2/3: ~10 min.

The total is about **1-3 hours of one H200**. Rental disk ≥ 600 GB (287 GB weights + 101 GB cache + room). The pilot measures real s/step, which replaces the MFU guess in this
table.
