# Feasibility: our own loop plugin for Hy4-flash (IQR-V4 u3)

Subagent `hy4-loop`, plan `looped-qfn`, 2026-12-02. Lane `cpu` only: code reading, web reading, `rad-info` on the
container. Nothing was built, served or downloaded (one shallow source clone of keptn's plugin repo, 11 MB, into the
session scratchpad for reading).

Target container: `SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad` (128.6 GiB; arch `hyv4flash`,
source quant none; 42 trunk layers; expert gate_up u3 trellis, expert down w4nl64, trunk u5 trellis / int8, Engram
tables E4M3, DFly2 drafter in layers 42-51 of the directory).

Source labels used below:
- **K** = keptn's plugin source, `codeberg.org/keptn42/radiance-exl3-oot`, tag `exl3-2.4.1-r3.1`, commit `09d77fc`,
  folder `plugins/hyv4flash_exl3/`. Link form:
  `https://codeberg.org/keptn42/radiance-exl3-oot/src/tag/exl3-2.4.1-r3.1/plugins/hyv4flash_exl3/<file>#L<line>`.
- **F** = Code000's fork, local clone `LAB/Projects/RadianceHy4Flash/arch/hyv4flash/` (same file names; line numbers
  differ by a few tens).

## 0. Verdict

**Feasible with caveats.** The serving side is the easy half; the adapter is the hard half.

| Part | Verdict |
|---|---|
| Loop mechanics in a Hy4 plugin (per-pass state, LoRA hooks, entry gate and mixer), no core change | **Feasible.** Every mechanism in SPIKE.md has a counterpart in the Hy4 plugin (section 2). |
| Fork base | **keptn's out-of-tree `hyv4flash` on stock 2.4.1**, source public, Apache-2.0. One unverified point: it has not been run on the IQR-V4 u3 file here (section 1). |
| Per-pass state cost | **Small.** Hy4 has no recurrent state; 30 of 42 layers are 512-token sliding windows. A 12-layer core costs +3.6 KiB per token and +5 MiB per sequence per card per extra pass (section 2.4). |
| Untrained repeat | **Cheap to try, low expected gain.** Public evidence: naive repeats mostly hurt, and block repeats on MoE models thrash routing (section 3a). |
| Our own trained adapter | **Possible, but not on this machine in practice.** A differentiable Hy4 forward exists (PyTorch, transformers PR 50903). It needs a rented 141 GB-class card, a trainer port and several weeks (section 3b). |

Shortest credible path to a first measured number: gate 0 (does keptn's plugin serve u3), then the untrained repeat
with a damping scalar and a paired probe sweep, about one week elapsed (section 4).

## 1. Which plugin serves u3 today, and which to fork

### What exists

| Base | What it is | Serves u3? | Source |
|---|---|---|---|
| **(a) Code000 fork** `github.com/Code000-211/RadianceHy4Flash` | A **full engine fork**, not a plugin: `project(radiance VERSION 2.2.0)`, `core/` + `abi/` differ from v2.2.0 by 128 files, +12,432 lines; `libr4d/` by +18,048. | **Yes.** The u3 file's own card names it as the required engine, and its README has a TP2 recipe for u3. | Public, Apache-2.0. |
| **(b) keptn `radiance-exl3-oot`** | Out-of-tree plugins for **unmodified stock 2.4.1** (ABI 46): `architectures/hyv4flash.so` + `kernels/libr4d_hy4flash.so` + `exl3i.so`. | **Very likely, not verified by a run.** See below. | **Public, Apache-2.0**: `codeberg.org/keptn42/radiance-exl3-oot` (full C++ and HIP source, `install.sh`, tests). |

Corrections to the brief:
- The local clone `LAB/Projects/RadianceHy4Flash` is **not at `a9d03cbe`**. It is at `855f2b6b` (2026-11-30, branch
  `claude/peaceful-wright-hhqnhi`), 567 commits later. `a9d03cbe` had ABI 44; the fork's head says ABI 46, but its
  `abi/` differs from stock 2.4.1's ABI 46 in 15 headers (`rad_builder.h` 303 lines, `rad_runtime.h` 118). The two
  "46"s are not the same interface.
- The build at `BIG1/Brilliance 2/linux-work/radiance-hy4` is at `a9d03cbe` (ABI 44), so it is stale.
- The local `radiance-exl3-oot/pkg` is the **binary release r1**. The source repo is at r3.1 (2026-12-02).

### Does keptn's plugin serve the IQR-V4 container?

Evidence for yes:
- It registers as `hyv4flash @ (unquantised)` (`rad-info --plugins` on `radiance-exl3-oot/home`), the same
  architecture id and source quant as the u3 file (`rad-info`: `architecture hyv4flash`, `source quant (none)`).
- Its source is Code000's plugin with EXL3 added, not replaced. Against F's head it differs by about 320 lines in
  7,400 (`hyv4flash.cpp` 167, `hyv4flash_moe.h` 50, `hyv4flash_dfly.h` 41, the rest under 25 each).
- The IQR paths are still in the source: trunk linears accept "the IQR trellis such as u5" (K `hyv4flash.cpp:32-34`,
  `hyv4flash_common.h:252, :481`); routed experts keep `expert_iqr` (K `hyv4flash_moe.h:400-405`) and the IQR
  gate_up fold (K `hyv4flash_moe.h:106-114`).
- The r1 binary's refusal text lists every u3 encoding as served: "the rotated computed trellis under one f32 scale a
  row" (u3 gate_up), "the codebook at E4M3 scales a 64 ... under a fixed f32" (w4nl64 down), "the IQR trellis, rotated
  u4/u5 with a zero point" (trunk).
- `libr4d_hy4flash.so` carries the IQR kernels (`gemm_iqr_nt_m64`, `cMoeGemmIqr`, `cGemmNtQGatedIqr`).

Evidence against, or missing:
- keptn's READMEs and model cards claim **EXL3-V3 only**. The EXL3 card lists u3 only as a "prior IQR baseline".
- The local runs under `radiance-exl3-oot/runs` are EXL3 only (m300-m450).
- The changelog plans "continue `libr4d_hy4flash` delta pruning" for r4, so IQR kernels could be dropped later.
  Pin the tag.

So this is **gate 0** for any path: about 30 minutes on the GPU lane to load u3 at TP2 with keptn's plugin on the
stock binary and compare greedy output with the fork.

### Recommendation: fork keptn's plugin (b)

- It runs on the **stock 2.4.1 binary with its own Radiance home**, the same pattern as the qwen4exp port. The
  port's loader, kernels, tests and build setup carry over (section 4).
- The plugin is self-contained: its blocks (`Attn`, `Indexer`, `Ffn`, `Junction`) live in the plugin's own headers,
  so loop hooks are edits to plugin files, not forked copies of `arch/common` headers. The one shared piece is the
  MoE block `rad::exl3::MoeQEXL3` in keptn's `common/exl3_arch/`.
- Its kernel library already has what the loop needs: `lora_shrink`, `lora_expand` and `hc_project` schemas
  (K `plugins/libr4d_hy4flash/r4d_rows.cpp:4531, :4535, :4061`).
- Licence allows it (Apache-2.0, with NOTICE credits to Code000, Deadcode and others).

Costs of this choice:
- No vision on stock 2.4.1 (`mm-max-patches: 0`) and a chat-template override (K `README.md`, "Stock Radiance
  v2.4.1 core gaps"). Text-only is enough for a loop study.
- u3 speed on this plugin is unmeasured. F's README reports TP2 u3 at about 75 tok/s without the drafter and
  140-150 with DFly2. Our own F measurement is TP4 213.9 (older commit).

Fallback: fork inside Code000's engine (a). It certainly serves u3, has vision and the owner's benchmark history, and
also has LoRA ops. It means building a second engine and losing direct reuse of the stock-2.4.1 port project.

## 2. Hy4-flash as the plugin builds it, and how the loop maps on

### 2.1 Architecture (from `rad-info` metadata and K `hyv4flash.cpp:1-49`)

| Item | Value |
|---|---|
| Trunk | 42 layers, hidden 3072, **4 hyper-connection streams** (wide stream 12,288), vocab 120,832 |
| Hyper-connections | **iHC**: one read gate and one write gate per block, no mixing matrix; a sandwich norm behind each block |
| Attention | Gated **MLA** everywhere: `q_a` 3072→1024, `q_b` to heads, `kv_a` 3072→576 (latent 512 + shared rotary key 64), `kv_b` 512→heads, a sigmoid gate per value, a learned sink per head, `o_proj` |
| Sparse layers (DSA) | **12 layers**: 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41. 32 heads, full-context latent cache, a compressed indexer (16 heads x 128, keys pooled 4 tokens a group, top 512 groups). Dense at or below 2,048 tokens of context |
| Sliding layers (SWA) | **30 layers** (three before each sparse layer from layer 2 on). 64 heads, **window 512** |
| Feed-forward | Layer 0 dense (13,824). Layers 1-41 latent MoE: router (sigmoid, expert bias) and shared expert read the hidden state; `latent_in` 3072→1536, **512 routed experts, top 16**, in a 1536-wide latent; `latent_out` 1536→3072 |
| Engram | Hashed bigram/trigram lookup **in front of layers 1, 11, 21, 31** (16 heads x 96, about 165M rows a table, 15.06 GiB each as E4M3, 63.4B parameters), gated per stream |
| Drafter | **DFly2**, 5 layers, reads the target's cache and selection at sparse layers **25, 29, 33, 37, 41** |
| Recurrent state | **None.** No GDN or SSM layers |
| Size | 155.5B parameters without Engram; 148.6B of them are routed experts (41 x 512 x 7.08M) |

The loop survey's line "every layer carries an MLA latent KV plus a DSA indexer" is wrong for Hy4: only 12 layers
keep a full-context cache.

### 2.2 Per-pass state: virtual layer ids

The SPIKE mechanism applies unchanged, because the blocks take the layer as a plain field used only for KV operands:
- `Attn::layer` (K `hyv4flash_attn.h:149, :204`), used in `kv_cache(kv, layer)` (`:639-722`).
- `Indexer::layer` (K `hyv4flash_indexer.h:120, :142`), used for `tail` and `index` (`:412-480`).
- Binding is `rad_bind_layer_kv(b, l, group)` (K `hyv4flash_attn.h:222`, `hyv4flash_indexer.h:157, :247`).

KV groups (K `hyv4flash.cpp:203, :726-735, :866-895`):

| Group | Kind | Holds | Per pass? |
|---|---|---|---|
| `kv_latent_sparse` | FULL, bf16, block 4 | one 576-wide latent row per token per sparse layer | yes |
| `kv_latent_sliding` | WINDOW 512, bf16 | the same row, last 512 tokens, per sliding layer | yes |
| `kv_index_keys` | FULL, bf16, dense-read | one pooled 128-wide key per 4 tokens per sparse layer | yes |
| `kv_index_tail` | LINEAR | raw-key ring, (4 + speculation) x 128 | yes |
| `kv_engram_tokens` | CONV | token-id history | **no** (token ids, the same in every pass) |

Design: `VL(p, l) = 64 + (p-1)*32 + (l - core_start)` bound in the four per-pass groups; the pass-p block is a copy
of the declared `Attn`/`Indexer` struct with `layer = VL`. Weights and buffers are shared.

All three paged groups are **replicated** across ranks ("every rank computes the whole latent rows",
K `hyv4flash.cpp:1272-1280`), so each card pays the full size at TP2.

### 2.3 Where plain x and y exist for LoRA

We design the adapter, so we choose targets with plain buffers. All buffers below are bf16 unless noted
(K `hyv4flash_attn.h:72-118`, `hyv4flash_moe.h:215-249`, `hyv4flash_common.h:701-707`).

| Target (HF name) | x | y | Fusion to switch off on looped layers |
|---|---|---|---|
| `q_a_proj` | `tr.xn` [T, 3072], the block's normed input | `aw.qa_raw` (before the fused norm) or `aw.qa` | none (K `hyv4flash_attn.h:252-286`) |
| `kv_a_proj_with_mqa` | `tr.xn` | `aw.row` [T, 576], before norm, rotary and store | none; the fused front `mla_row_norm_rope_store` runs after the GEMM |
| `linear_gate` | `tr.xn` | `aw.gate` [T, heads x 256] | none (the `q_a`+gate dual launch still writes both planes) |
| `q_b_proj` | `aw.qa` normed [T, 1024] | `aw.q_nope`, `aw.q_rope` (rows split per rank) | `RADIANCE_HY4_FOLD_QROPE` if it rotates inside the launch |
| `o_proj` | `aw.ag` [T, heads x 256], gated output, this rank's heads | `aw.o` [T, 3072], a partial sum before the all-reduce | `FUSE_EXPAND_QUANT` (it writes the codes of `ag` directly) |
| `kv_b_proj` | **none in the absorbed path**: keys are folded into the query, values are expanded inside `mla_expand_gate` | - | **Leave it out of the adapter.** |
| MoE router `gate` | `tr.xn` (FFN input) | `mw.moe.logits` f32 [T, 512] | `router_fuse` (fused sigmoid + top-k + scatter; K `hyv4flash_moe.h:332`) |
| shared expert gate_up | `tr.xn` | `mw.sgu` | `decl_gated_fold_iqr` (K `hyv4flash_moe.h:106-114`) |
| shared expert down | `mw.sff`, declared only when the arm is unfused (K `hyv4flash_moe.h:241-244`) | `mw.sout` | the same fold, `FUSED_QUANT` |
| `routed_expert_down_proj` (`latent_in`) | `tr.xn` | `mw.lat.x` [T, 1536] | none |
| `routed_expert_up_proj` (`latent_out`) | the routed sum in `mw.lat.x` | `mw.routed` [T, 3072] | `FUSE_GATHER_Q8` (the gather writes int8 codes only) |

Notes:
- Every fusion above has an unfused path already, behind a global env switch. The fork makes each switch per layer.
- The two latent projections are a lever QFN does not have: a rank-16 LoRA on `latent_in` changes what all 16 routed
  experts read in that pass without touching an expert.
- Row-parallel targets (`o_proj`, shared down, `latent_out`) add the delta to a per-rank partial before the exact
  all-reduce, as in the QFN design.

### 2.4 Residual stream for the entry gate and mixer

- The wide stream is one buffer, `tr.h` [T, 12288], written in place by each block's `ihc_post`
  (K `hyv4flash_common.h:701-707`).
- By default a **junction** kernel fuses "all-reduce → sandwich norm → ihc_post → next ihc_pre → next input norm"
  (K `hyv4flash_common.h:709-721`). That hides the point between two layers.
- The plugin already has the form we need: **`tail 0`** stops the junction behind `ihc_post`, used where "an Engram
  sits in front of the next layer and writes h between" (K `hyv4flash.cpp:935-940`). The step then issues the
  unfused read and norm (`if (!entered) l.hc_attn.pre(...)`, K `hyv4flash.cpp:1496-1500`).
- So: declare `tail 0` junctions at the loop boundaries and in front of each mixed layer; `anchor` is `tr.h` after
  the last prelude layer, `m_prev` is `tr.h` after the last core layer. Cost: about 2-3 extra launches per mixed
  layer.
- Precedent that the plugin may rewrite `tr.h` after a layer: the control-vector projection `HcProject`
  (K `hyv4flash.cpp:943-946, :1641`).
- Norm constants differ from QFN: `rms_norm_eps` 1e-5, `hc_eps` 1e-6 (`rad-info`). Our adapter defines its own.

### 2.5 Which block, and what a pass costs

Layers come in groups of four (3 sliding + 1 sparse) from layer 2. Published loops sit between 0.33 and 0.67 of depth
(QFN 16-31 of 48; RYS II's best block 24-35 of 64; the training-free paper 0.45-0.60).

**Proposed core: layers 14-25** (three whole groups, 0.33-0.62 of depth; sliding 14-16, 18-20, 22-24; sparse 17, 21,
25). Prelude 0-13, coda 26-41.
Cheaper alternative: **layers 14-21** (two groups), which keeps the drafter's first tap layer (25) out of the loop.

Two Hy4-specific points inside either core:
- **Engram in front of layer 21.** It depends on token ids only. Rule to choose: add it in pass 0 only, or in every
  pass. One flag; the untrained sweep tries both.
- **DFly2 reads layer 25.** If 25 is looped, the drafter must read the last pass's cache and selection
  (`d.kvl`, K `hyv4flash_dfly.h:322, :467`). Draft acceptance will change either way and must be measured.

Per-pass state, exact bf16 cache, **per sequence, per card at TP2** (both cards hold a full copy):

| | Per token | Fixed per sequence | At 32K context | At 128K context |
|---|---|---|---|---|
| One sparse layer | 1,216 B (latent 1,152 + index key 64) | 2.3 KiB tail | 38 MiB | 152 MiB |
| One sliding layer | 0 | 576 KiB (512 x 1,152 B) | 0.56 MiB | 0.56 MiB |
| **Core 14-25, one extra pass** | **3,648 B** | **5.1 MiB** | **119 MiB** | **461 MiB** |
| Core 14-21, one extra pass | 2,432 B | 3.4 MiB | 79 MiB | 307 MiB |
| Stock model, for scale | 14,592 B | 16.9 MiB | 473 MiB | 1.84 GiB |

GDN/SSM state: none. An extra pass over 14-25 is +25% cache per token and +12/42 = **+29% trunk work**.
Rough decode at T=2 without the drafter: 75 → about 55-58 tok/s on the fork's TP2 numbers.

### 2.6 Risks specific to Hy4

- **Expert traffic.** At TP2 most of the 128.6 GiB file lives in host memory and experts are tiered. Looped layers
  route twice per token with different inputs, so they touch more distinct experts per step. Speed loss may exceed
  29%.
- **Drafter.** DFly2 was trained on stock hidden states and caches. Acceptance under a loop is unknown.
- **Pipelined prefill, last-layer tail compaction, streamed KV** (`--kv-resident`): off for looped layers in a first
  cut, as in the QFN plan.
- **In-step checkpoint cut** lists the latent groups explicitly (`m.cut.groups`, K `hyv4flash.cpp:1276-1277`); it
  needs checking with virtual layers.
- **Unverified base** (gate 0, section 1).

## 3. The adapter problem

No loop adapter for Hy4 exists (SURVEY.md; nothing new found today).

### (a) Untrained repeat of a middle block

Public evidence:
- **RYS II** (dnhkng, Qwen3.5-27B, dense): the best blocks gain little. `(26,34)` gives math +0.028 and EQ +0.101
  on 120 math and about 139 EQ items; many blocks lose; single-layer repeats "almost never helped". **No MoE and no
  multi-stream results.** Fine-tunes are mixed (SURVEY.md: 32/49 against a 45/49 baseline).
- **Training-Free Looped Transformers** (arXiv 2605.23872): "naive K-fold looping degrades performance almost
  universally" (-17.7 points on a 16-task macro at K=6). On MoE models, **block mode thrashes routing** (Moonlight
  GPQA -2.0); "layer mode" (repeat each layer in turn, routing computed once) with a **damped update**
  `x ← (1-1/K)·x + (1/K)·g(x)` gives +0.8 to +2.6 points, mostly on knowledge multiple choice, mostly on small models.
- Trained adapters start from "pass 2 changes nothing" (zero-init gates; the DS4.1 post says one pass is bit-for-bit
  stock). Their gains come from training, not from the repeat.

Honest expectation for Hy4: most configurations neutral or worse, a few within ±1-3 points, which is inside the
noise of small probes. It will not produce gains like alesha's (+8 to +18 points).

What it costs: the plugin fork with virtual layers, a repeat schedule and one damping scalar on the block's write
(about 500-700 lines), no adapter file.

How to measure quickly:
- Probes: RYS-style small sets for search (16 math + 16 EQ per configuration), then a re-measure of the shortlist on
  larger paired sets. Existing local harnesses: `local/ds41-iq` (LiveBench subset), Aider Polyglot.
- Sweep: cores {10-13, 14-17, 14-21, 14-25, 18-25, 22-29} x damping {1.0, 0.5} x Engram rule, about 20-30
  configurations, drafter off.
- Per configuration: about 4-6 minutes of probes at 8 clients, plus a restart (156-348 s load, keptn's changelog)
  unless the plugin re-reads its loop settings at run time. About 5 hours of GPU lane for the sweep.

### (b) Training our own adapter (alesha's recipe: frozen base, entry gate, mixers, rank-16 LoRAs)

What the two public successes spent:

| | Qwen3.8-Flash-Next (alesha-pro) | DeepSeek-V4.1-Flash (Jason Titus) |
|---|---|---|
| Steps | 1,200 distillation steps (600 at 2k + 600 at 4k tokens) + 200 RLVR steps | 300 supervised steps |
| Loss | KL distillation + stop guard + drafter-bridge alignment; then on-policy RLVR over verified T=2/T=3 rollouts | not stated |
| Hardware | H200, FP8 base in vLLM/PyTorch | 96 GB RTX PRO 6000, then 141 GB H200; 4-bit routed experts streamed; prelude states precomputed (40 KB a token) |
| Cost | a **$500** H200 grant covered training and the paired 64k evals | **about $44** |
| Code | `jasontitus/loopedqwen-next` (`scripts/train_fp8_sft.py`, `train_fp8_rlvr.py`, MIT) | `jasontitus/mlx-stq-trainer` (MLX; not read) |

Is there a differentiable Hy4 forward?
- **Yes: PyTorch through Hugging Face transformers PR 50903** (not in a release). Tencent's own `finetune/` folder
  uses it with DeepSpeed, LLaMA-Factory and ms-swift, with LoRA on `q_a, q_b, kv_a, kv_b, o_proj`. keptn's KL
  reference ran this model "in HF transformers, fp32, on CPU".
- vLLM (`vllm/vllm-openai:hy4-flash` image), SGLang, Code000's and keptn's code are inference only.

Can it be trained on this machine (4x R9700 32 GB, 121 GiB RAM)?

| Need | Size | Fits here? |
|---|---|---|
| Official bf16 weights | 441 GB repo; 311 GB without Engram | no (128 GB VRAM, 121 GiB RAM) |
| Tencent's stated minimum for LoRA | "4 machines with 32 GPUs (at least 96GB ...), at least 2TB CPU memory per machine" | no |
| Trimmed setup: prelude 0-13 precomputed, only layers 14-41 loaded, experts at 4 bits, trunk bf16 | about 51 GB experts + 8 GB trunk + head, plus activations for T=2-3 at 2-4k tokens | **on paper, across four cards**; one H200 easily |
| The same with FP8 experts | about 102 GB + 8 GB | no here; one H200, tightly |

Why "on paper" is not "yes":
- It needs PyTorch on ROCm for gfx1201 with ROCm 10.2 (**not checked**), a custom quantized-expert module (no
  bitsandbytes path on ROCm), and a four-card device split with one card active at a time.
- My estimate of speed: 5-10 times slower per step than one H200, so **300-1,000 hours** with all four cards
  occupied for 1,200 steps. That is 2-6 weeks with no other GPU use.
- The base in PyTorch would be Tencent's weights requantized, not our u3 codes. alesha trained on FP8 and served on
  4-bit and 3-bit GGUF with the gains intact, so the mismatch is probably tolerable. Unproven for Hy4.

Helpful facts:
- Training at 2k tokens keeps the sparse layers **dense** (the indexer only selects above 2,048 tokens), so no
  gradient through the top-k selection is needed. 4k steps would need it handled.
- The prelude cache is 24.6 KB a token (12,288 bf16). 5M tokens is about 123 GB of disk.
- Training data can be generated here: Hy4's own T=1 answers and thinking traces through Radiance (about 700 tok/s
  at 16 clients on TP4, so 10M tokens in about 4 hours).

Realistic plan: **rent**. One H200 (141 GB), FP8 or 4-bit experts, prelude cached. My estimate: 40-100 H200-hours
for 1,200 distillation steps plus 20-50 for evals, about **$200-600**; an RLVR stage would add about as much.
The weights (441 GB bf16, or `tencent/Hy4-flash-FP8`, size not checked) go to the rented machine, not to SERVE.

Licence: the Tencent Hy License 1.0 counts fine-tuned and modified weights as derivative works and allows
redistribution with notices; an adapter for our own use is not a problem.

Work items: port the loopedqwen trainer to Hy4's modules (1-2 weeks), data generation (2-3 days), training and
evals (1 week), the Radiance side with adapter loading and LoRA hooks (1 week, mostly reuse).
Risk: two public successes, both by people with a working trainer; none on Hy4; Hy4 has twice QFN's active
parameters and an Engram inside the candidate core.

### (c) Other credible options

1. **Gradient-free calibration of a few loop scalars.** With the untrained repeat in place, fit 12-30 numbers (a
   write damping per repeated layer, a blend back toward the anchor) by CMA-ES or coordinate search, using Radiance
   itself as the forward engine. Objective: KL against stock on its own answers plus a small probe set. No autograd,
   no PyTorch, no rental. It is the training-free paper's damping, tuned instead of fixed. About 2-3 days on top of
   (a). Upper bound is probably a couple of points.
2. **Use someone else's trainer and compute.** alesha-pro already publishes Hy4-Flash quants and has the recipe;
   Jason Titus's trainer ported to a second model for under $50. Asking either whether a Hy4 adapter is planned costs
   nothing. If one appears, our work shrinks to the serving plugin (section 2), which paths (a) and (b) need anyway.
3. **Do nothing for Hy4 and put the effort on models with a trained adapter** (QFN now; DS4.1 next, per SURVEY.md).
   This is the best value per day if the goal is quality, not Hy4 specifically.

## 4. Paths, effort, and what the qwen4exp port gives us

| Path | First measurable result | Effort (elapsed) | Cost | Chance of a clear gain |
|---|---|---|---|---|
| **G0** gate: keptn plugin from source on stock 2.4.1, load u3 at TP2, greedy vs fork, quick BetterBench | "u3 runs on stock + plugin: yes/no, tok/s" | half a day, about 30 min GPU lane | none | - |
| **A** untrained repeat + damping, probe sweep | paired probe scores per core at T=2 | 2-3 days code and tests + 1-2 days GPU lane, about **1 week** | none | low |
| **C** scalar calibration on top of A | best calibrated configuration vs stock | **+2-3 days** | none | low to moderate, small size |
| **B** own trained adapter | T=1 vs T=2 on a held-out set | **4-6 weeks** | $200-600 rental (more with RLVR) | moderate; real risk of no gain |
| **B-local** the same, trained on the R9700s | as B | 6-10 weeks, GPUs blocked 2-6 weeks | power only | lower (toolchain risk) |

Shortest credible path: **G0 → A → C**, then decide on B from what A and C show and from whether alesha-pro or
Jason Titus plan a Hy4 adapter. A and C build exactly the plugin that B needs for serving, so nothing is thrown away.

Reusable from the qwen4exp port (phase 2):

| Piece | Reuse for Hy4 |
|---|---|
| Virtual-layer scheme and "copy the block struct with `layer = VL`" | as is |
| `loop_adapter.{h,cpp}`: safetensors parse, per-pass fold, per-rank slice, device upload | as is for path B if our adapter keeps the same key scheme; widths become 3072 x 4 |
| `loop_kernels.hip` (`loop_entry_pre`, `loop_mix_norm`, `loop_scale_cols`) | as is (stream count and width are parameters); path A's damping scalar is `loop_scale_cols` |
| `lora_shrink`/`lora_expand` usage, slot arrays, PERSIST buffers and the liveness pin op | as is |
| Env-var options, T=1 bit-identity check, Python reference and golden-vector tests | as is; the entry and mixer math is model-agnostic |
| Out-of-tree project layout, own Radiance home, build against the stock SDK | as is |
| Block hooks in `rad_block_gdn_q.h`, `rad_block_attn_gated_q.h`, `rad_block_moe_q.h` | **not reusable**: Hy4 has its own `Attn`, `Indexer`, `Ffn`, `Junction` |

Size of the Hy4 plugin work: about 500-700 lines for path A; about 1,200-1,800 for path B's serving side (the QFN
spike estimated 1,300-1,700 for its own).

## 5. Not verified

- keptn's plugin actually loading and running the u3 file (gate 0).
- PyTorch-ROCm wheels for ROCm 10.2 on gfx1201.
- The state of transformers PR 50903 and the size of `tencent/Hy4-flash-FP8`.
- Rental prices and all GPU-hour figures in section 3b: they are my estimates from the two public cost figures.
- `jasontitus/mlx-stq-trainer` and the vLLM loop training scripts were not read; alesha's GPU-hours are not published.
- Whether `FOLD_QROPE` and `FUSE_EXPAND_QUANT` leave the bf16 planes unwritten (read from comments, not traced).

## 6. Sources

Local:
- `rad-info` and `rad-info -v` on the u3 container (stock `build/bin/rad-info`); `rad-info --plugins` on
  `radiance-exl3-oot/home`.
- `SERVE/models/hf/keptn/hy4-flash-iqr-v4/README.md`, `kl-stats.md`.
- `LAB/Projects/RadianceHy4Flash` (`git describe` = `v2.2.0-1026-g855f2b6b`; `README.md:89-123` for TP2 speeds).
- `LAB/Projects/radiance-exl3-oot/pkg/.../README.md`, `NOTICE`, `examples/hy4-flash-tp2.yaml`; `strings` on
  `hyv4flash.so` and `libr4d_hy4flash.so`.
- `out/inputs/looped-README.md:172-191` (training stages, the $500 grant), `looped-ckpt_final.json`.

Web (read 2026-12-02):
- https://codeberg.org/keptn42/radiance-exl3-oot (source, `CHANGELOG.md`, plugin READMEs)
- https://github.com/Code000-211/RadianceHy4Flash
- https://huggingface.co/tencent/Hy4-flash (architecture table, transformers PR 50903, `finetune/` requirements,
  Tencent Hy License 1.0), https://huggingface.co/tencent/Hy4-flash-base
- https://recipes.vllm.ai/tencent/Hy4-flash.md
- https://huggingface.co/keptn/hy4-flash-exl3
- https://github.com/jasontitus/loopedqwen-next
- https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/
- https://dnhkng.github.io/posts/rys-ii
- https://huggingface.co/papers/2605.23872
