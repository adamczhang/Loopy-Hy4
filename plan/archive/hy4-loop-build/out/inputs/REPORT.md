# Hy4-flash loop adapter: what it would take

Plan `hy4-loop-report`, writer, 2026-12-02. Built from `out/pricer/`, `out/trainer-scout/` and `out/plugin-scout/`.
Prices were read 2026-12-02 and keep their source. **Every time, speed and size marked *est.* is an estimate**, with the
arithmetic in the input file named beside it. Nothing here has been measured on Hy4.

## 1. The answer

A trained Hy4-flash loop adapter takes **about 16-24 agent-days of desk work** (most of it coding on Codex), **about
22-30 hours of our own GPU lane** (warm-up model, serving tests, Hy4 data generation), and **one short rented pilot**
of about **5-9 hours on one 192 GB MI300X, about $12-22 (*est.*)**, or $0 if AMD's free $100 credit is granted. The
$100 budget therefore buys the pilot **with room for a failed first attempt and a second run**. The pilot measures the
one number nobody has: real seconds per step. If that number lands near the central estimate (*est.* 37 s per
49k-token step on an H200), the **full 1,200-step run costs about $43-80**, so it may also fit inside $100. At the
pessimistic end it costs $108-210 and needs a new approval. No Hy4 loop adapter or Hy4 port of the trainer exists
anywhere yet (trainer-scout, searched 2026-12-02).

## 2. The route: learn small, then a Hy4 pilot

Coding goes to **Codex gpt-6.2-sol** (the owner's OpenAI credits). Research, review, evals design and explainers go
to **Opus 5.5 / Fable**. The owner approves each rental and phase change and does any sign-up.

| Phase | What | Agent-days (*est.*) | Our GPU lane (*est.*) | Cash | Who |
|---|---|---|---|---|---|
| P0 | This report | done | 0 | $0 | Opus |
| P1 | PyTorch-ROCm venv (torch 2.15.0+rocm10.2, Triton 3.9.0, AMD `whl-next`); port loopedqwen-next to a generic layer runner; **Qwen2.5-0.5B smoke test** (identity gates, losses, checkpoints) | 1-2 | 2-4 h | $0 | Codex; Opus reviews |
| P2 | **Warm-up on Moonlight-16B-A3B** (MLA, sigmoid-router MoE; 32 GB download): 300 steps × 16k tokens, 0.9-2.5 h a run, about 3 runs + probes vs the published training-free loop | 2-3 | 6-10 h | $0 | Codex trains; Opus designs evals, writes explainer |
| P3 | **Hy4 trainer port** (1,400-2,000 lines at 2k context) + tests on a tiny random Hy4 config on CPU (T=1 identity, gradients, Engram cache, checkpoint round-trip) + FP8 `e4m3fn→fnuz` conversion test + rental runbook | 5-7 | ~0 (CPU) | $0 | Codex; Opus reviews |
| P4 | **Serving G0 + path A** (section 3), including the untrained core sweep that confirms the core choice | 2.5-3.5 | 7-7.5 h | $0 | Codex; Opus analyses |
| P5 | **Pilot data**: prompt pool, Hy4 T=1 answers on Radiance u3, verification, tokenising (section 4) | 1-2 | 2-2.5 h | $0 | Codex |
| P6 | **Rented Hy4 pilot** (section 5): weights, prelude cache, pre-flight, 100 steps (gate at 75), evals, tear-down | 1 | 0 | **$12-22 (*est.*)**, cap $40 | Codex runs runbook; owner rents |
| P7 | **Serving path B** (adapter in Radiance), built against a synthetic adapter before P6, then the pilot adapter | 3-5 | 1.5 h + 3-4 h | $0 | Codex |
| **Total P1-P7** | | **16-24** | **22-30 h** | **$12-40** | |
| P8 (later, own approval) | Full 1,200-step run: ~15M unique tokens of data (~10 h of our lane), rental, evals vs the quality bar | 2-3 | ~14 h | $45-75 central, up to $210 (*est.*) | |

P3 is desk-only and can run alongside P2 and P4. Only one CPU-heavy or GPU job runs at a time on the machine.

## 3. Serving plugin work (Radiance + keptn's plugin, pinned to r3.1 `09d77fc`)

| Step | What | Agent-days | Heavy lane | GPU lane (*est.*) | Lines (*est.*) |
|---|---|---|---|---|---|
| **G0** | Does stock Radiance 2.4.1 + keptn r3.1 *release binary* serve our u3 container at TP2? No build. 5 greedy prompts, tok/s, Engram placement, DFly2 baseline | 0.5 | none | 45-75 min | ~40 (YAML) |
| **A** | Untrained repeat with damping: virtual layers, junctions, `route=fresh|reuse`, env switches, CPU graph tests; A-gate (T=1 bit-identical, T=2 coherent, tok/s) + 24-config sweep (cores 11-20, 14-21, 14-25, 21-30 × damping × mode) | 2-3 | 30-45 min | ~1 h gate + ~5.5 h sweep | ~1,100 incl. tests |
| **B-serving** | Load and apply a trained adapter: Q's `loop_adapter` loader and `loopk` kernels reused (~1,000 lines verbatim), new Hy4 hook glue for 11 LoRA sites, fusion switches, zero-adapter gate | 3-5 after A | 45-60 min | 1.5 h before training, 3-4 h evals after | ~1,900 |

G0 gates everything: if u3 fails on stock 2.4.1, the fallback is a fork inside Code000's engine (+1 engine build).
keptn plans to delete the IQR kernels after r3.1, so we vendor r3.1. The **adapter file format** (alesha/Strata key
scheme, F32 safetensors + JSON sidecar, D = 12,288) is fixed in `plugin-scout/plugin.md` (c); the trainer writes
exactly that, so the loader is reused unchanged.

## 4. Training data

| | Pilot | Full run (later) | Warm-up |
|---|---|---|---|
| Steps × tokens/step | 100 × 32,768 (8,192 × 4) | 1,200 × 49,152 | 300 × 16,384 |
| Unique tokens (*est.*) | 3.3M + 0.15M held out | ~15M (× 4 epochs) | 2-5M |
| Source of answers | Hy4's own T=1 answers on Radiance u3 | same | public traces / own T=1 |
| Our GPU lane to generate (*est.*, 700 tok/s at 16 clients) | 2-2.5 h | ~10 h | 0 |
| Prelude cache on the rental (30.7 KB/token) | 101 GB | 461 GB | minutes, local |

- **Prompts only** from open sets: OpenMathInstruct-2 (CC-BY), OpenR1-Math (Apache), OpenCodeReasoning (CC-BY),
  WebInstructSub (Apache), Tulu-3 / UltraChat (retention). KodCode is CC-BY-NC: own use only, flagged.
- Mix 40% math, 25% code, 15% science/MC, 20% chat; 10% thinking-off. **Keep only verified-correct answers** plus
  20% unfiltered chat. Documents ≤ 2,048 tokens, so Hy4's sparse attention stays dense and needs no new backward.
- No stored teacher logits: the KL teacher is the frozen model's own T=1 pass, computed live ("self-distillation").
- Only a ~30 MB token file goes to the rental; the prelude cache is built there (cheaper than uploading 101 GB).
- Hy4 licence clause on using outputs was not re-read; read it before any release.

## 5. Training compute

### 5.1 Cheapest credible price per GPU type (read 2026-12-02)

| GPU (memory) | Cheapest credible | $/GPU-h | Next options | Source |
|---|---|---|---|---|
| **MI300X (192 GB)** | **DigitalOcean**, 1x droplet, disk (720 GiB + 5 TiB) included | **2.59** | Hot Aisle 2.99; AMD Developer Cloud **$100 free credit** (application, 30-day expiry) | https://www.digitalocean.com/pricing/gpu-droplets ; https://hotaisle.xyz/pricing ; https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html |
| **H200 (141 GB)** | **RunPod Community**, per second | **3.59** | Vast.ai H200 NVL 3.48 (few hosts, median 4.00); DigitalOcean 4.47 | https://www.runpod.io/pricing ; console.vast.ai public search API |
| RTX PRO 6000 (96 GB) | Vast.ai median / RunPod Community | 1.47 / 1.69 | Hyperbolic 2.09 | https://www.runpod.io/pricing |
| H100 (80 GB) | Vast.ai / RunPod PCIe | 1.74-2.16 / 1.99 | too small for FP8 experts | same |
| 8-GPU nodes | CoreWeave H200 spot | 23.68 / node | 4 node-hours = $100; no fit | https://www.coreweave.com/pricing |
| Flat-fee plans | Colab, Kaggle, Paperspace, Lightning | — | none offers one GPU ≥ 100 GB except hourly-billed H200 credits (Lightning 30 credits ≈ 6.7 h, Modal $30/month ≈ 6 h) | `pricer/flat-fee.md` |

**Rent vs local vs flat-fee:** local (4× R9700, 128 GB total, 32 GB a card) is free and right for P1-P5 and P7, but
cannot hold Hy4's trained layers (FP8 experts L14-41 alone are 101.5 GB). Flat-fee plans top out at 80-96 GB a GPU;
they help only as a CUDA cross-check for the small model. **The Hy4 pilot must be rented.**

**OpenAI credits:** the ~20,000 ChatGPT/Codex plan credits buy **no GPU time**. They are not API credits, Codex cloud
has no GPU, and OpenAI fine-tuning cannot train open-weight models (help.openai.com/en/articles/12642688,
read 2026-12-02). They pay for the **Codex desk work** (trainer port, data scripts, plugin code), which is the
largest labour cost here.

### 5.2 Reconciling the step time (disagreement a)

| | pricer | trainer-scout |
|---|---|---|
| Source | FEASIBILITY 3b: 40-100 H200-h for 1,200 steps, **never measured, step size not stated** | FLOP count: 74.7 GFLOP/token (T=2/3 mix) × tokens/step ÷ achieved FLOP/s |
| Per step | **2-5 min** | **15-112 s at 49,152 tokens** (MFU 25% → 3.3%), central **37 s** (10%) |
| 1,200 steps | 40-100 h | 4.9-37.5 h, central 12.4 h |

**Reasoning.** At 49,152 tokens a step, 2 min means 30.6 TFLOP/s achieved (3.1% of an H200's 989 TF) and 5 min means
12.2 TFLOP/s (1.2%). The one measured run of this trainer family (Jason's QFN merge, 2× RTX PRO 6000) achieved
≥ 16.6 TFLOP/s, about 3.3%, and that is a lower bound (its wall time included evals). So the study's **2 min/step is
trainer-scout's pessimistic end, and 5 min is below anything measured**. Hy4 does carry real reasons for a low MFU
(eager attention in PR 50903, small top-16-of-512 expert GEMMs in a 1,536 latent), so I plan the **budget on the
pessimistic end (≈ 2 min per 49k step = 75 s per 32k pilot step on an H200)** and the **schedule on the central 37 s**.
The pilot exists to replace both with a measurement.

**What the pilot is, therefore:** not pricer's 150 steps in 15.8 h, but **100 steps × 32,768 tokens** (3.3M tokens,
one epoch of the pilot data), with Jason's abort check at step 75 (held-out `loop_gain_T2` > 0.01 nats/token), and an
optional second epoch to 200 steps if the gate passes. Training time is **42 min central, 2.1 h pessimistic on an
H200**; on an MI300X at 0.5-1.0× H200 speed (*est.*, ROCm software maturity), 0.7-1.4 h central and up to 4.2 h.

| Pilot line (*est.*) | Hours | MI300X DO $2.59 | H200 RunPod $3.59 |
|---|---|---|---|
| Setup: image, PyTorch, 287 GB FP8 download, load, smoke | 1.0-1.5 | | |
| Prelude + Engram cache, 3.3M tokens | 0.25-0.5 | | |
| Pre-flight gate | 0.1 | | |
| Train 100 steps | H200 0.7-2.1; MI300X 0.7-4.2 | | |
| Evals: held-out NLL T=1/2/3, small paired probe | 1.0-2.0 | | |
| Tear-down, save adapter and logs | 0.2 | | |
| **Total, central / pessimistic** | MI300X 4.5 / 8.5 h; H200 4.2 / 6.4 h | **$11.7 / $22.0** (disk included) | **$15.0 / $23.0** + ~$1 disk |
| Second epoch to 200 steps | +0.7-4.2 | +$2-11 | +$2.5-7.5 |

**Stop rules:** stop and re-plan if steps 1-10 run below **200 tokens/s** (164 s per pilot step; Jason's own
pre-flight floor is 180 tok/s at T=3), or if training has not started within **3 h** of the rental. Pilot cash cap
**$40**, which leaves ≥ $60 of the $100.

### 5.3 GPU-hours for the full 1,200-step run (*est.*, 59M token-visits)

| | Training GPU-h | + fixed (setup, 15M-token cache, evals) | Cash |
|---|---|---|---|
| H200 $3.59, central / pessimistic | 12.4 / 37.5 | +4-6 h | **$59-66 / $149-156** |
| MI300X $2.59 at 0.5-1.0× H200 | 12.4-24.8 / 37.5-75 | +4-6 h | **$43-80 / $108-210** |
| Study's figure (FEASIBILITY), H200 | 40-100 | +20-50 h evals | $144-359 (+$72-180) |

Memory decides the microbatch: Jason's 24,576 × 2 fits only the MI300X; an H200 runs 8,192 × 6.

### 5.4 Pilot hardware (disagreement b)

| | 1× H200 141 GB | **1× MI300X 192 GB** | 2× 96 GB (RTX PRO 6000) |
|---|---|---|---|
| Price | $3.59/h RunPod Community | **$2.59/h DigitalOcean, disk included; or AMD $100 credit** | 2 × $1.47-1.69 = $2.94-3.38/h |
| Memory fit (*est.*) | Core 14-25: ~130 GB at 8k microbatches **only after a sink-aware SDPA** replaces eager attention (137 GB eager); core 11-20: ~141 GB, **does not fit** | 150-165 GB at 16-24k microbatches; any core fits | FP8 fits only as a 2-card pipeline split (one card busy at a time) |
| Speed vs H200 | 1.0 (CUDA kernels are the trainer's home) | 0.5-1.0 *est.* (1,307 TF peak bf16; software less tuned) | ~0.3-0.5 *est.* |
| $ per H200-equivalent hour | 3.59 | 2.59-5.18 | ~6-11 |
| Code risk | trainer written CUDA-first; port debugged on ROCm locally would not be what runs | `e4m3fn→e4m3fnuz` conversion (a known transform: reinterpret the bytes, double the block scale, map byte 0x80 to zero); Triton tuned for wave64 | pipeline split + more code |
| Fit with P1-P2 local ROCm work | different stack | **same ROCm 10.2 / PyTorch / Triton stack** (CDNA3, not RDNA4: retuning, but no port) | different stack |

**Recommendation: 1× MI300X.** Cash per useful hour is about even with the H200 (it depends on a speed nobody has
measured), so the decision rests on the other three rows: it is the only card with real memory headroom (no sink-SDPA
prerequisite, larger microbatches, any core), it runs the same software stack the owner is learning on the R9700s,
and AMD's free credit can make the pilot cost $0. Apply for the credit **only when P3's tests pass** (30-day expiry);
if it is refused, pay DigitalOcean. **Fallback: H200 at RunPod** if the FP8 conversion test or the Triton kernel fails
on ROCm, with core 21-30 or 14-25 and the sink-aware SDPA. Reject 2× 96 GB: no cheaper and the most code.

### 5.5 Loop core (so the trainer and plugin agree)

Engram adds hashed n-gram memory **in front of 0-based layers 1, 11, 21, 31** (checkpoint keys
`model.layers.{1,11,21,31}.engram_layer`; the config's `engram_layer_ids [2,12,22,32]` count from 1, which is why
trainer-scout and plugin-scout name different numbers for the same layers).

| Core (coda after it) | Engram | Resident FP8 experts | FLOP/token vs 14-25 (*est.*) | Drafter (DFly2 reads 25-41) | Depth (QFN core: 33-67%) |
|---|---|---|---|---|---|
| 14-25 (study's choice) | **inside** (layer 21): needs a `pass0` or `every` rule, implemented identically on both sides, untested either way | 101.5 GB | 1.0 | layer 25 looped: acceptance risk | 33-62% |
| **11-20** | at the core's entry: lands in the anchor (`engram_rule: anchor`), no rule to invent | 112 GB | ~1.07 | clear | 26-50% |
| 21-30 | at the core's entry (`anchor`) | 76 GB | ~0.77 | layer 25 looped | 50-74% |

**Recommendation: core 11-20, coda LoRA on 21-28, `engram_rule: anchor`.** It removes the Engram double-add question
(risks R2) and the drafter conflict (R6b) at once; its cost is about 7% more compute and 11 GB more memory, which the
MI300X absorbs. Path A's sweep (P4) measures all four cores untrained before any rental; switch to **21-30** only if
it beats 11-20 there by a clear margin or if the pilot is forced onto an H200. Core range is a config value in both
trainer and plugin, so the switch costs no code.

## 6. Risks

| # | Risk | Likelihood | Cheap test |
|---|---|---|---|
| 1 | u3 fails on stock Radiance 2.4.1 + keptn r3.1 | low-medium | **G0**: release binary, no build, 45-75 min GPU |
| 2 | Step time far worse than estimated (MFU < 1.5%) | medium | Moonlight warm-up gives a first MFU on ROCm; pilot steps 1-10 vs the 200 tok/s stop rule |
| 3 | Hy4-flash-FP8 does not load or dequantise correctly in PyTorch (no tested load in PR 50903) | medium | On CPU: load one FP8 shard, dequantise one layer, compare with the same layer from the bf16 repo (a few GB) |
| 4 | MI300X FP8 format (`fnuz`) conversion wrong | medium | CPU unit test with `torch.float8_e4m3fnuz` on real expert tiles; the 5-min pre-flight on the rental |
| 5 | Backward through iHC, Engram gate and the `swiglu_limit` clamp untested anywhere | medium | Tiny random-config tests on CPU: gradients reach every adapter tensor, none reach the base, T=1 bit-identical |
| 6 | PR 50903 changes before merge (indexer redesign #51202) | high that it changes; low impact | Pin the PR commit; tiny-config tests catch drift |
| 7 | Loop gives no gain on Hy4 (pilot shows nothing) | medium-high for 100 steps | Path A untrained sweep first; step-75 `loop_gain_T2` > 0.01; treat a null pilot as "learned the stack", the stated goal |
| 8 | MoE routing thrash on repeated passes; T=2 speed loss beyond the naive 75 → 58 tok/s | high | A-gate: tok/s and pass-0 vs pass-1 expert overlap with `route=fresh` vs `reuse` (~30 min GPU) |
| 9 | Train/serve mismatch (FP8 PyTorch vs u3 Radiance) erases the gain | medium | Shared zero-adapter and random-adapter golden tests; T=2 KL check on 160 prompts |
| 10 | Debugging on the rented card burns the budget | medium | Rehearse the whole runbook on Moonlight locally; 3-hour "not training yet" stop; $40 pilot cap |
| 11 | AMD credit refused or expires unused | medium | Apply only after P3; DigitalOcean at $2.59 is the paid fallback |
| 12 | keptn removes IQR kernels upstream | high, low impact | Vendor r3.1 source and `.so`s |

## 7. Decisions for the owner

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Pilot card | MI300X (AMD credit, else DigitalOcean $2.59) / H200 RunPod $3.59 / 2× 96 GB | **MI300X**, H200 as fallback |
| D2 | Apply for AMD Developer Cloud $100 credit (owner's sign-up) | now / after P3 tests pass / not at all | **After P3** (30-day expiry) |
| D3 | Loop core | 11-20 / 14-25 / 21-30 | **11-20**, confirmed by path A's sweep |
| D4 | Pilot size and stops | 100 steps × 32k (+ optional 2nd epoch) with $40 cap, 200 tok/s and 3-hour stops / pricer's 150 steps in 15.8 h | **100 steps, $40 cap, both stops** |
| D5 | Warm-up model (downloads 1 + 32 GB) | Qwen2.5-0.5B then Moonlight-16B / 0.5B only / OLMoE | **0.5B then Moonlight** |
| D6 | Our GPU lane, ~22-30 h over P1-P7, shared with the RadianceHy4Flash project | schedule now / after that project frees the lane | Schedule G0 + P1 first (≈ 3-5 h) |
| D7 | Serving path A before the pilot | yes / skip to B | **Yes**: free, tells whether looping helps at all, picks the core |
| D8 | Full 1,200-step run | decide after the pilot's measured step time | **Defer**; approve only if the pilot's cost projection is ≤ $100 |
