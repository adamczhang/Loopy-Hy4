# Trainer: how the Qwen loop adapter is trained, and what a Hy4 port changes

trainer-scout, 2026-12-02. Sources read (code cloned to `out/trainer-scout/src/`, no weights):
- `jasontitus/loopedqwen-next` (MIT, HEAD of `main` on 2026-12-02): `scripts/train_fp8_sft.py` (532 lines),
  `scripts/train_fp8_rlvr.py` (356), `scripts/run_option2_continual_merge.py`, `src/looped_qwen_next/{model.py 1451,
  loop_math.py 851, h200_kernels.py 974, anchor_store.py 622}`, `README.md`, `docs/PROGRESS_2026-11-30.md`.
- `alesha-pro/Strata` branch `feat/looped-qwen4exp` (commit `aebf1cf`): `vllm_looped_qwen38/.../layers.py` (701),
  `modeling_looped_qwen4_exp.py` (1166), `README.md`.
- Hy4 shapes: `tencent/Hy4-flash` `config.json` (`text_config`, read 2026-12-02).
- Arithmetic: `calc.py` / `calc.out` in this folder. Everything marked *estimate* comes from there.

**Important:** alesha's own trainer is **not public**. Strata's `layers.py` says it matches "`looped_qwen38.py`
bit-for-bit", but that file is in neither repo. Strata holds only the inference plugin. Jason Titus's
`loopedqwen-next` is the only public PyTorch trainer for this adapter family. It loads and writes alesha's `v3` format,
so it is the one to port.

## 1. The training loop (loopedqwen-next, `train_fp8_sft.py`)

**What is frozen:** 100% of the base (`p.requires_grad_(False)` on every base parameter, `model.py:254`). Pass 0
through the core runs under `torch.no_grad()` with core LoRAs off, so T=1 stays bit-identical to stock. The pre-flight
gate checks this: `max|h(T=1) − h(T=2)| ≤ 1e-4` at step 0 (`train_fp8_sft.py` preflight).

**What is trained** (`loop_math.py`, `LoopNextConfig`):

| Module | Shape (QFN) | Init | Role |
|---|---|---|---|
| `FourStreamWorkspaceEntry` | `entry_a` [128, 2·4D], `entry_b` [4D, 128] + per-stream gates `g_state`, `g_mix` (base + per-pass + per-remaining-passes) | B ≈ 1e-3, gates 0 | pass-p input = `anchor + tanh(g_s)·(rms_match(s_prev) − anchor) + g_m·B·A·[norm(s_prev), norm(anchor)]` |
| `GroupedCrossPassMixer` (one per listed core layer; alesha used all 16, Jason's default `19,23,27,31`) | `mix_a` [128, 4D], `mix_b` [4D, 128], `gamma`, `delta_kappa` per stream and pass | gates 0 | before layer l in pass p: `x + dκ·x + γ·B·A·norm(m_prev[l])`, where `m_prev` is the same layer's input in pass p−1 |
| `HorizonLoRALinear`, rank 16, α 32, B = 0, per-pass/remaining conditioning | core L16-31: GDN `in_proj_qkv,z,a,b,out_proj`; QSA `q,k,v,o_proj`; shared expert `gate,up,down`; optional router LoRA (rank 8) | B = 0 | per-pass change to each frozen linear |
| Coda LoRA | the same sites on L32-39 (L40-47 frozen as "readout") | B = 0 | lets the coda read a looped state |
| (alesha v3 only) `dflash_bridges.*` | 9 matrices | - | keeps the DFlash2 drafter aligned (λ 0.02) |

Size on QFN: 70.2M params (268 MB fp32). Every gate starts at 0, so step 0 equals stock at any T.

**Inputs:** a *boundary anchor store*. Before training, one forward pass of embed + prelude L0-15 (with the 51.2B PLE
table) writes `anchor_h` [L, 4·D] bf16 per document (QFN: 20 KB/token), plus `input_ids` and `prompt_len`, with
SHA-256 checks (`anchor_store.py`, `--produce-anchors`, "a 3-minute HBM pass"). The prelude and PLE are then unloaded.
Training reads anchors and runs only core + coda.

**Forward per microbatch** (`model.forward_from_anchor`):
1. Pass 0 over the core, no grad → `s_0`. The same no-grad state also runs through the frozen coda + final HC mixer to
   give the **online teacher** (stock T=1 hidden states). No stored teacher logits are needed.
2. Passes p = 1..T−1: entry gate, then for each core layer an optional mixer + the layer with pass-p LoRAs. Each
   layer is wrapped in `torch.utils.checkpoint` (`use_reentrant=False`).
3. Coda with coda LoRAs → HC mixer → `lm_head`.

**Loss** (`loop_math.chunked_head_ce_kl_stop`, 1,024-token chunks, about 1.5 GiB peak):
`CE(next token on the response, per-document weight 1/n or 1/√n)` + `λ_kl · KL(teacher top-128 ‖ student)` (λ 0.2) +
`λ_stop · KL(Bern(p_stop teacher) ‖ Bern(p_stop student))` over the `</think>`/`<|im_end|>` ids (λ 0.15; alesha 0.50).
"Retention" bins (25% of steps) use KL only (`ce_mask = 0`). T is drawn from `--train-passes 2,3` each microbatch.

**Optimiser:** AdamW β (0.9, 0.95). LR 1e-4 for entry/mixers, 2.5e-5 for LoRAs, gates ×15 with wd 0, separate grad
clipping for gates and LoRAs, cosine with 15 warm-up steps.

**Sizes and steps:**

| | Jason SFT (`train_fp8_sft.py` defaults) | alesha Stage 1 (README) | Jason Option-2 merge (measured) |
|---|---|---|---|
| Packed length | 24,576 (4-token aligned, first-fit-decreasing) | 2k, then 4k sequences | 8,192 |
| Tokens/step | 24,576 × grad-accum 2 = **49,152** | not published | 16,384 |
| Steps | 300 (= 14.7M tokens) | 600 @2k + 600 @4k, then 200 GSPO RLVR | 24 |
| Hardware | 1× H200 (pre-flight floor 180 tok/s at T=3) | H200 ($500 Vast.ai grant incl. 64k evals) | 2× RTX PRO 6000 (96 GB), **~14 min** |
| Early abort | step 75 if held-out `loop_gain_T2` < 0.01 nats/token | - | - |

The QFN sparse attention needed a vectorised indexer and block-sparse attention above 2,048 tokens
(`h200_kernels.py`). At 2k or below it is dense.

**MoE base path:** `FP8RoutedExperts` + `FrozenFP8GroupedMoEFn`, a custom `autograd.Function` that keeps experts in
FP8 with [128,128] block scales, dequantises tiles in SRAM inside a **Triton** grouped GEMM, and returns exact `dx` and
`d(routing weights)` without dW. Triton is the only non-PyTorch dependency, and Triton also runs on ROCm.

**RLVR (`train_fp8_rlvr.py`):** GSPO with sequence-level ratios (clip 0.15), G = 4-6 T=3 rollouts + 2 T=1 references
per prompt, 2 prompts/step, 80 steps by default, depth bonus 0.3, KL 0.04, stop 0.10. The model is split across two
96 GB cards (L0-23 / L24-47). This stage is not needed for the pilot.

## 2. Porting to Hy4: what changes

Hy4 has the same skeleton (4 hyper-connection streams, frozen MoE, sigmoid router with expert bias). Hidden size is
3072 (QFN 2560), so the stream is 12,288 wide. Proposed core is L14-25, coda LoRA L26-33, per FEASIBILITY.md 2.5.

| Area | QFN code | Hy4 change | Lines (*estimate*) |
|---|---|---|---|
| Entry, mixers, LoRA, losses (`loop_math.py`) | model-agnostic | Reuse. Set `hc_count=4, hidden=3072`; stop ids `</think>`/`<|eos|>` from Hy4's tokenizer (eos 120025) | ~20 |
| LoRA sites (`model.py` `_wrap_layer_linears`) | GDN 5 + QSA 4 + shared 3 | Attention: `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj`, and the value gate (`linear_gate`). `kv_b_proj` can be trained in PyTorch, but Radiance's absorbed path has no plain x/y for it (FEASIBILITY 2.3), so **leave it out** to keep the adapter servable. MoE: router `gate` (rank 8), shared expert `gate/up/down`, **`latent_in`/`latent_out`** (one rank-16 LoRA here changes what all 16 routed experts read). Names follow PR 50903's module names (check them against the merged file) | 120-200 |
| Layer runner (`_run_single_layer`, `forward_from_anchor`, `unload_prelude`) | Qwen4Exp layer, `hyper_connection_mixer` | Call Hy4's decoder layer with **iHC** read/write gates and the sandwich norm. The stream state between layers is the 4×3072 `h`, which is what the entry and mixers read. Use the unfused PyTorch path (the junction fusion exists only in Radiance). Final HC merge before the norm and `lm_head` (fp32 head, `enable_lm_head_fp32`). Position ids/mRoPE for text only. Sliding window 512 and learnable sinks come from the HF layer | 300-450 |
| Sparse attention / indexer | vectorised QSA indexer + block-sparse attention | **None at ≤2,048 tokens**: Hy4's DSA is dense up to 2,048 tokens (`index_topk 2048`), so the indexer's top-k never cuts and needs no gradient. Train at 2k only for the pilot. A 4k stage would need a sync-free compressed indexer + block-sparse attention (port of `h200_kernels.py` 1-2, **+400-600 lines**). The indexer stays frozen either way (hard top-k has no gradient; Jason freezes it too) | 0 (2k) / 400-600 (4k) |
| MoE (`FrozenFP8GroupedMoEFn`) | experts [E, 2I, H] gate_up / [E, H, I] down, FP8 [128,128] | Hy4 experts live in a **1536-wide latent** (`latent_in` 3072→1536 → 512 experts top-16 → `latent_out`), `routed_scaling_factor 3.998`, `swiglu_limit 10.0` (a clamp, so its gradient needs care), `norm_topk_prob`. Adapt the tensor layout and scale format to `tencent/Hy4-flash-FP8`'s quantization_config. 16 of 512 experts at 8k tokens is ~256 rows per expert, so batch ≥ 8k per microbatch | 150-250 |
| **Engram** (no QFN equivalent; QFN's PLE sat in the prelude) | - | Engram sits at HF `engram_layer_ids` [2,12,22,32]. **22 and 32 fall inside core/coda**. The lookup depends on token ids only, so **precompute** the two layers' hashed n-gram embeddings (2 n-gram orders × 768 = 1,536 values/token/layer, 6 KB/token bf16) into the anchor store, and keep the tables off the GPU. They are **BF16 even in the FP8 repo, 31.68 GB each**. PR 50903 already lets tables sit on CPU and move only the looked-up rows, which confirms that the lookup is a token-id gather. Only the gate that reads h runs live. Engram in the core runs once (pass 0) or every pass: a flag, matching the Radiance plugin's rule. **Check the PR's Engram module first** to confirm that the lookup output does not depend on h | 120-200 |
| Anchor store / producer | [L, 10240] | [L, 12288] + Engram lookups. Producer = HF model L0-13 + Engram 2,12 + 22,32 lookups | 80-120 |
| Attention kernel | FLA/SDPA | PR 50903 is **eager-only** (learned sinks + DSA). Add a sink-aware SDPA (the sink as one extra key with zero value) so the S×S scores are not materialised; otherwise batch [B, 2048] and accept ~1.6 GB/doc/layer | 100-150 |
| Frozen FP8 non-routed linears | experts only | transformers' FineGrainedFP8 linears are inference-only. Add an autograd wrapper (dequantise → bf16 matmul, dX only), or dequantise to bf16 at load (+4 GB) | 60-100 |
| Junction | Radiance only | Nothing in PyTorch. On the serving side, `tail 0` junctions at the loop boundaries (FEASIBILITY 2.4) | 0 |
| Drafter (DFly2) | alesha trained `dflash_bridges` | Skip for the pilot. DFly2 reads L25/29/33/37/41; measure acceptance later | 0 |
| Checkpoint format | alesha v3 keys | Keep the same key scheme so the Radiance `loop_adapter.cpp` loader is reused (FEASIBILITY 4). Widths 3072×4 | 40-80 |
| Tests on a **tiny random Hy4 config** (e.g. 6 layers, hidden 256, 16 experts, top-4, 2 Engram rows) | 15 pytest | T=1 bit identity, step-0 identity at T=2/3, gradients reach every adapter tensor and none reach the base, Engram-cache equivalence, checkpoint round-trip. Runs on CPU, no weights | 250-400 |
| Train script + rental runbook | - | Args, Hy4 chat template, val/abort, a one-command pre-flight gate (5 min), auto-upload of logs and adapter | 150-250 |

**Port size (*estimate*):** about **1,400-2,000 new or changed lines** at 2k only (+400-600 for 4k), on top of about
3,000 reused lines (`loop_math`, packer, anchor store, optimiser groups, losses, checkpoint I/O). Adapter *estimate*:
**69M parameters, 263 MiB fp32** (entry 4.7M, 12 mixers 37.7M, core LoRA 15.9M, coda LoRA 10.6M; `calc.out`), close to
QFN's 70.2M.

**Agent days (*estimate*):** 5-7 days of desk work to write it and pass the tiny-config tests on CPU. Then 1-2 days of
bring-up on a real GPU, split between the warm-up model locally and the pre-flight gate on the rental. FEASIBILITY's
"1-2 weeks" includes the bring-up and is consistent with this. The warm-up phase (warmup.md) is extra, but it removes
most of the bring-up risk from the paid hours.

Hy4-specific risks for the port:
- PR 50903 is open and unreleased, and its indexer is being redesigned (#51202). Pin the PR commit. It supports gradient checkpointing, but attention is eager-only and an FP8 load is untested (hy4-pytorch.md §1).
- FP8 checkpoint layout unverified for routed experts in the latent.
- `swiglu_limit` clamp + Engram + iHC in the backward pass: none of these is exercised by any public loop trainer.
- The base in training is Tencent's FP8. The served base is our u3. QFN showed FP8 → 3-4 bit transfer; unproven on Hy4.

## 3. Has a Hy4 loop adapter or a Hy4 port of this trainer appeared?

**No.** As of 2026-12-02, nothing exists on HF (model/space search for hy4 + loop/looped/recurrent: 0 results; 224 "hy4" models filtered: 0), on GitHub (repo search; code search not run because it needs auth), or on Codeberg (rate-limited; a web search found nothing). `jasontitus/loopedqwen-next` has **0 forks**. alesha-pro's only Hy4 repo is a GGUF quant. Adjacent work: `markldn/looped-qwen38-amd` (the QFN loop adapter running on **RDNA4/HIP**, pushed 2026-12-02) and `markldn/looped-qwen38-rocm` (looped Qwen3.8-27B T=4 on an R9700 via vLLM), both worth reading before the ROCm work. Queries and URLs are in `web-facts.md` §3.
