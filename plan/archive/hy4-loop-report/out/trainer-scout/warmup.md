# Warm-up models for the local learn-the-stack phase

trainer-scout, 2026-12-02. Sizes and licences come from the Hugging Face API (`/api/models/<id>?blobs=true`, read
2026-12-02). None of these models is on SERVE in Hugging Face format today: `model_library.md` lists only a Radiance
container of Qwen3.6-35B-A3B. Each needs a download later, with the PM's go.

Constraints: 4× R9700, 32 GB each. Base frozen, adapter trained, same trainer code as Hy4 (warmup.md feeds
trainer.md). Better still if the model has a public loop result to compare against, and is MoE.

R9700 throughput used below: AMD spec page (https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html, via search 2026-12-02): **191 TFLOPS dense FP16 matrix**, 383 dense FP8 (E4M3/E5M2), double those with sparsity. Achieved rate assumed 5-15% of peak for an eager PyTorch MoE with
checkpointing on RDNA4, which gives 10-29 TFLOP/s. *Estimate.*

## Candidates

| | **Moonlight-16B-A3B-Instruct** (recommended) | Qwen2.5-0.5B-Instruct (smoke test) | OLMoE-1B-7B-0125-Instruct (fallback MoE) |
|---|---|---|---|
| HF id, licence | `moonshotai/Moonlight-16B-A3B-Instruct`, MIT | `Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0 | `allenai/OLMoE-1B-7B-0125-Instruct`, Apache-2.0 |
| Size | 15.96B params, 31.9 GB bf16, ~3B active | 0.49B, 1.0 GB | 6.92B, 13.8 GB, ~1.3B active |
| Architecture | `deepseek_v3`: 27 layers, hidden 2048, **MLA** (`kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`; no q_lora, so `q_proj` directly), **64 routed experts top-6, sigmoid router with expert bias (`noaux_tc`)**, 2 shared experts, layer 0 dense | dense, 24 layers, GQA | 16 layers, 64 experts top-8, softmax router |
| Closeness to Hy4 | **Best available:** MLA names match Hy4's `kv_a/kv_b/o_proj`; sigmoid+bias router and shared expert as in Hy4. Missing: hyper-connection streams (hc = 1), Engram, DSA, latent MoE | plumbing only | MoE only |
| Public loop result | **Yes:** Training-Free Looped Transformers (arXiv 2605.23872) report Moonlight: block-mode repeat thrashes routing (GPQA −2.0), layer mode with damping helps. That is the untrained baseline our trained adapter should beat | **Yes:** Shapiro, arXiv 2608.11233: a 6M-param adapter on a frozen Qwen2.5-0.5B matches a full-block copy. The closest published analogue of the recipe | none found |
| Fit on R9700 | Prelude L0-8 cached, L9-26 resident: about 21 GB bf16 + head 0.7 GB + about 4 GB activations at 8k tokens. **2 cards** comfortably (pipeline split), 1 card tightly | 1 card, trivially | 1 card |
| Loop config | core L9-17, coda LoRA L18-23 | core L8-15 | core L5-10 |
| Adapter size (*est.*) | about 6-8M (2048-wide single stream: entry 0.8M, 9 mixers 4.7M, LoRA ~1.5M) | ~3-6M | ~3-5M |
| FLOPs/token (*est.*, T∈{2,3}, same formula as `calc.py`) | about 18 GFLOP (layer ≈ 83M active × (2+2+9+6)·9 layers + head 335M × 8) | about 6 GFLOP | about 10 GFLOP |
| Local time (*est.*) | 300 steps × 16k tokens = 4.9M tokens × 18 GFLOP = 8.8e16 FLOP ÷ 10-29 TFLOP/s = **0.9-2.5 h** of one card's lane, plus anchors (minutes) | a few minutes per run, so a 50-run hyperparameter grid fits in an afternoon | about 0.5-1.5 h |
| Data | 2-5M tokens (see data.md): public reasoning traces as CE targets + online KL to its own T=1, or its own T=1 answers if a server is available | 0.5-1M tokens of the same | as Moonlight |

## Recommendation

**Moonlight-16B-A3B-Instruct** is the warm-up model, preceded by a one-day **Qwen2.5-0.5B** smoke test.
- The 0.5B run checks the trainer end to end (anchors, entry, mixers, LoRA, losses, the step-0 and T=1 identity gates,
  checkpoints) in minutes per run, with Shapiro's result as a sanity reference.
- Moonlight is the cheapest model that exercises the hard parts Hy4 shares: MLA LoRA sites, a sigmoid-router MoE with
  shared experts, the frozen-expert autograd path, and the Triton grouped GEMM on ROCm. It also has a published
  untrained-loop number (2605.23872) to beat, which measures "did training add anything" the same way the Hy4 pilot
  will. Its weights (32 GB) are a reasonable download and fit two of our cards.
- What it cannot rehearse: four hyper-connection streams (only a tiny random-init Hy4 config tests those, see
  trainer.md), Engram, DSA above 2k, and the latent MoE. The trainer keeps `hc_count` as a parameter so the same
  code runs with hc = 1 and hc = 4.

Success bar for the warm-up (proposal): held-out `loop_gain_T2` > 0.01 nats/token by step 75 (Jason's abort rule),
T=1 bit-identical to stock, and a paired probe gain over both stock and the training-free damped repeat on a small
set (GPQA-style MC + math).

Prerequisites: a PyTorch-ROCm venv inside the project (rocm-local.md: AMD's `whl-next` index has torch 2.15.0+rocm10.2.0
cp314 + triton 3.9.0 rocm10.2) and the PM's go for the GPU lane.
