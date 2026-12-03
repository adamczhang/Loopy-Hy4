# Loop survey: which other local models could be "looped" on Radiance 2.4.x

Subagent `loop-survey`, plan `looped-qfn`, 2026-12-02. Research only (lane `cpu`): `rad-info` on every container,
the two model catalogs, web reading. Nothing was downloaded, built or served.
Public claims below are **self-reported by their authors** (small n, often one person); none was reproduced.

## 1. Short answer

- **One local model is already looped:** Inkling-2-Mini. Radiance's stock `inkling2` plugin runs its native 3-pass core
  (layers 6..17 three times, each pass with **its own KV and conv state**, `arch/inkling2/inkling2.cpp:1-35`). It is an in-tree
  precedent for the qwen4exp port: per-pass state as extra bound layer applications already works in Radiance.
- **Trained loop adapters exist publicly for three other base models the owner has:** DeepSeek-V4.1-Flash (jasontitus,
  35M params, 2026-12-01), Qwen3.6-35B-A3B (LoopedPhai, but trained on a fine-tune), Gemma-4-31B (Loop-Compact, but tied to
  its own compressed base, so it does not fit a stock container).
- **Untrained repeats (RYS-style) are documented to help the Qwen 27B dense hybrid family** (Qwen3.5-27B, a Qwen3.8-27B
  GGUF), with mixed results on fine-tunes.
- **The QFN variants (Swift-1.5 tier-S/L, davetha uncensored) can use the looped qwen4exp plugin as is.** The adapter
  was trained on stock weights. Broot-65B (a 256-expert pruned sibling) is reported to gain from it zero-shot, so the
  adapter may survive moderate weight changes. That is untested on these builds.

## 2. Local containers and verdicts

Verdict key: **(a)** a trained loop adapter exists, **(b)** none exists but the architecture is loop-friendly, **(c)** poor fit.
"Serves" = what runs it today: stock 2.4.1 home (`build/radiance_home/architectures`), or an out-of-tree home.

| Container (owner/repo) | Base model | Arch id, layers | Serves on | Verdict |
|---|---|---|---|---|
| StillDeadcode/qwen3.8-next-flash-iqr-v4 | Qwen/Qwen3.8-Flash-Next | qwen4exp, 48 | stock `qwen4exp_fp8` | **(a)** the plan's target: [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (also merged variant [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next), code [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)) |
| frank8465/Swift-1.5-…-tier-s, -tier-l | ukisai/Swift1.5-Qwen3.8-Flash-Next (fine-tune) | qwen4exp, 48 | stock | **(a), transfer untested.** Same plugin and adapter; the adapter was trained on stock weights |
| BIG1 davetha/qwen3.8-flash-next-uncensored-iqr-v4 | Qwen3.8-Flash-Next, abliterated | qwen4exp, 48 | stock | **(a), transfer untested.** Same open question as [halogen #293](https://github.com/peonist-ai/halogen-flash-server/issues/293). alesha-pro's own uncensored kit pairs the adapter with abliterated weights, which is weak evidence it works |
| StillDeadcode/inkling-2-mini-iq4r-v4 | thinkingmachines/Inkling-2-Mini | inkling2, 24 physical (48 applications) | stock `inkling2` | **Natively looped.** Prelude 0-5, core 6-17 ×3, coda 18-23. Release `is_varloop=0`, and the plugin refuses any schedule other than 3 passes. Changing T is untrained and has no public evidence. Nothing to add |
| bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad, …-IQ2XXS-vision-uncensored-rad | deepseek-ai/DeepSeek-V4.1-Flash-1017, abliterated | deepseek41, 40 | stock `deepseek41` (2.3.0+ with PR #650) | **(a)**, trained on stock weights: [Looped DeepSeek-V4.1](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/), [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval). Abliteration transfer is untested |
| mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad | DeepSeek-V4.1-Flash-1017 (stock weights) | deepseek41, 40 | **not stock**: mikoskinen's fork image with the radiance-exl3 plugin | **(a)**. Closest to the adapter's training weights, but it does not run on the stock build |
| StillDeadcode/qwen3.6-35b-a3b-iq8r | Qwen/Qwen3.6-35B-A3B | qwen35moe, 40 (3 GDN : 1 attention, 256 experts) | stock `qwen35moe_fp8` | **(a), weak.** [LoopedPhai-A1-35B](https://huggingface.co/ramachandrajoshi/LoopedPhai-A1-35B) loops L16-27 ×T. It was trained on the Phai-A1 fine-tune, the author says it is "untested on other finetunes", and its evidence is held-out loss only |
| StillDeadcode/qwen3.8-27b-iqr-v4 (iq4r-l, iq8r) | Qwen3.8-27B | qwen35, 64 (dense, 3 GDN : 1 attention, MTP) | stock `qwen35_fp8` | **(b) plus an untrained repeat.** No trained adapter. A training-free RYS repeat exists: [XpressAI/Qwen3.8-27B-RYS-GGUF](https://huggingface.co/XpressAI/Qwen3.8-27B-RYS-GGUF) repeats L16-19 and keeps 4-layer GDN/attention groups whole. [RYS II](https://dnhkng.github.io/posts/rys-ii) on Qwen3.5-27B: block 24-35 (+17% layers) helps math and EQ probes. Per-pass state: 3 GDN states + 1 KV per repeated 4-layer group |
| BIG1 stigma604/hemmingway-1.5-unlocked-iq4r-v4-radiance | HemmingwayAI/Hemmingway-1.5 (Qwen3.8-27B fine-tune) | qwen35, 64 | stock | **(b).** Same as Qwen3.8-27B. RYS on fine-tunes is mixed (a Qwopus3.6 RYS variant scored 32/49 against a 45/49 baseline) |
| keptn/gemma4-31b-a4; BIG1 rkcth/Huihui-Gemma-4-31B-…-W4A8 | google/gemma-4-31B-it (rkcth: abliterated) | gemma4, 60 (sliding : full, dense) | stock `gemma4` family (keptn build: plugin not verified) | **(c) for reuse, (b) for the arch.** [Gemma-4-31B-Loop-Compact](https://huggingface.co/mattyxcakes/Gemma-4-31B-Loop-Compact) (the page names itself xmattwest/…) loops L24-42 K=1..4. It needs its own hourglass-compressed base (INT4/INT8, MLP -25%) and a 416 MB Procrustes bridge, so it does not fit a stock-weights container |
| keptn/gemma4-12b-i8g | gemma-4-12b-it | gemma4, 48 | stock | **(b).** No loop work found. Sliding-window layers make per-pass KV cheap (1024-token window), but only the full-attention layers need full KV |
| animusnull/glm-5.3-flash-iqr-v4 | zai-org/GLM-5.3-Flash | glm5next, 45 (linear attention + a few MLA full layers, 288 experts, hc ×4) | stock `glm5next` | **(b).** No public loop adapter. Linear-attention layers make per-pass state small. The MLA layers add a latent KV per pass, and the 4-stream hyper-connections resemble QFN's |
| keptn/hy4-flash-iqr-v4 (u3, u4); keptn/hy4-flash-exl3 (m300-m450) | Tencent Hy4-Flash | hyv4flash, 42 (DSA sparse MLA, 512 experts, hc ×4) | **not stock**: `hyv4flash.so` in RadianceHy4Flash and radiance-exl3-oot homes | **(b-).** No loop work. Corrected by hy4-loop (2026-12-02): 12 sparse-MLA + 30 sliding-window (512) layers, no GDN/SSM; per extra pass over core 14-25 about +3.6 KB/token and +5.1 MiB/sequence per card at TP2 (see out/hy4-loop/FEASIBILITY.md). The plugin is out of tree |
| gostar77/ernie-5.5-flash-iq8r-dspark-radiance | baidu/ERNIE-5.5-Flash-Preview | ernie55, 43 (hybrid MLA, 512 experts, hc ×4) | stock `ernie55` | **(b-).** No loop work. It is a preview model, and the plugin is young |
| StillDeadcode/minicpm5-2b-iq8r | openbmb/MiniCPM5-2B | llama, 42 (dense) | stock `llama_fp8` | **(b), testbed only.** The [training-free looped transformer](https://huggingface.co/papers/2605.23872) results are on dense models of this size. It is the cheapest place to try an untrained repeat, but the model has little value of its own |
| SDXL, Qwen-Image 2.1, Noct-Q V4, LTX-2.5, Breeze-TTS2, EmbeddingGemma-2 | image, video, TTS, embedding | sdxl, qwenimage21, ltx2, breeze, embeddinggemma2 | stock | **(c)** out of scope (diffusion retrofit exists only as research: LoopFit, arXiv 2611.32175) |
| `dspark-dlw-q8_0.rad` (×2) | DS4.1 DSpark drafter | deepseek41 | stock | n/a (drafter) |

## 3. Landscape (dated; all as of 2026-12-02)

**Trained adapters on frozen production models.** These use the same recipe as the QFN adapter: prelude, then a
looped core with zero-init entry gate, per-pass LoRA and a mixer, then a coda LoRA.
- **alesha-pro / Looped-Qwen3.8-Flash-Next** (MIT, updated ~2026-12-01). It loops L16-31 at T=1..3 (up to 8) and adds
  70.2M params (268 MB FP32). Per-pass GDN and QSA state. Self-reported: pooled think suites 68.3% → 86.7% at T=2, LCB
  v6 77.7 → 85.7. alesha-pro has no other looped adapter among its 19 repos (others are quants of GLM-5.3-Flash,
  Hy4-Flash, Inkling-2-Mini, DS4-Flash REAP and Qwen3.8-27B). Derivatives:
  - sliderforthewin merged variant plus MLX sidecars (336-problem scorecard 79.5% → 85.1%; AIME25 63 → 87, n=30).
  - [Broot-65B-A6B-GGUF](https://huggingface.co/thestashthai/Broot-65B-A6B-GGUF): adapter router-sliced to 256 experts.
    Code 4/8 → 8/8, but WikiText PPL worse (7.23 → 7.64). Most of the card is satire.
  - Feature request [halogen #293](https://github.com/peonist-ai/halogen-flash-server/issues/293), opened 2026-12-02:
    the only runtimes are Strata CUDA and vLLM 0.34+.
- **Looped DeepSeek-V4.1-Flash** (Jason Titus, [blog](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)
  2026-12-01; licence not stated).
  - Mechanism: it loops **L24-35** (12 of 40), with a coda LoRA on L36-39, T=2/3, and adds 35M params (~135 MB FP32).
    Per-pass state is an **isolated 128-token sliding-window KV slot per pass** (no full-context growth). Experts are
    reused, with routing recomputed on each visit.
  - Results: LCBv6 75.8% → 84.8% at T=2, with 27% fewer tokens (n=33; the stock run used DeepInfra).
  - Release: weights only as a release tarball in `dsv41-loop-eval`; no HF repo found, and `huggingface.co/jasontitus`
    returns 404. Runtimes are a vLLM `dsv41_loop` plugin and sushi (Metal).
- **LoopedPhai-A1-35B** (Qwen3.6-35B-A3B fine-tune; MIT adapter): 6.5M params, L16-27, T=3 default, vLLM plugin wheel.
  Held-out loss 0.680 → 0.582 at T=2; no generation evals yet.
- **Gemma-4-31B-Loop-Compact** (MIT, Nov 2026): L24-42 K=1..4 with Loop-LoRA plus a halting head. It is built on its
  own compressed base and runs only in custom PyTorch. Claims: 3-hop 3% → 72% at K=2.

**Natively looped open models.**
- Inkling-2-Mini (Thinking Machines, 2026-11-20; 26.4B-A3.4B, 24 layers, core ×3). On the local disk and served by Radiance.
- Ouro 1.4B/2.6B (ByteDance, Apache-2.0, 4 recurrent steps).
- Huginn-0125 (3.5B, Apache-2.0).
- Loopie 20B-A2B and 6B-A0.6B (arXiv 2607.16051).
- Accordion-6B-A0.5B (arXiv 2610.32492).
- Koi-4B / ELR (arXiv 2610.12582). Its design: per-pass conditioning on loop index and budget, **first-loop expert
  routes reused**, only the last loop's KV kept.
- Mixture-of-Recursions (2025, 360M checkpoints only).

**Retrofit research (trained).**
- McLeish et al. 2511.07384 (code plus HF collection tomg-group-umd/retrofitting-recurrence; TinyLlama, OLMo-2-1B,
  Llama-3.2-1B).
- Shapiro 2608.11233 (6M-param adapter on a frozen Qwen2.5-0.5B matches a full-block copy).
- LoopRes 2611.31094 (loop-aware attention residuals; up to 30B).
- "Learning from Recurrence" 2611.33468.
- LoopCD 2610.02185, the "loop_cd" decode trick the QFN adapter config carries.
- **"Looping deeper without growing the KV cache" 2611.13378**: on a looped DS4.1-Flash it reports 36.8× less KV per
  token. That would matter here if per-pass KV becomes the limit.

**Untrained repeats (no adapter).**
- [RYS / RYS II](https://github.com/dnhkng/RYS) (CC BY 4.0): duplicates a mid-stack block. On Qwen3.5-27B, block 24-35
  helps math and EQ, single-layer repeats do little, and fine-tunes are mixed.
- [Training-Free Looped Transformers](https://huggingface.co/papers/2605.23872) (2026-05): damped Runge-Kutta re-runs of
  a block centred at 0.45-0.60 of depth. It uses layer mode for MoE to avoid routing thrash. 27 of 45 cells improve by
  +1 to +2.6, and **naive looping degrades**.
- llama.cpp has no native support. Its blocker is the same one this plan solves: repeated layers need their own KV.

## 4. Top 3 candidates after Qwen3.8-Flash-Next

**1. DeepSeek-V4.1-Flash (bakon3 GGUF-based containers on stock `deepseek41`).**
- **Why it ranks first:** it is the only other local base with a **trained adapter that has generation evals** (LCBv6
  +9 points at T=2, -27% tokens) and the same recipe family as the QFN adapter: entry gate, core and coda LoRA,
  optional LoopCD. Porting would reuse the qwen4exp plugin's loop modules nearly one for one.
- **Per-pass cost is low** on paper: the adapter gives each extra pass only a 128-token SWA KV slot, and experts are
  reused. Each extra pass costs +12 layer-passes on 40, or +30% trunk work.
- **Drawbacks:**
  - DS4.1 is the owner's slowest model (TP4 ~80 tok/s, TP2 ~53), so +30% hurts.
  - The adapter ships as a GitHub release tarball, not on HF.
  - The only local stock-weights build (mikoskinen EXL3) needs a non-stock image. The stock-plugin containers are
    abliterated, and abliteration transfer is untested.
  - DS4.1's plugin carries CSA/compressed attention and 4-stream hyper-connections. How the adapter's "SWA-only
    per-pass slot" maps onto the compressed-attention branch needs reading `vllm_loop` before any estimate.

**2. Qwen3.8-27B (and Hemmingway-1.5) on stock `qwen35`: an untrained repeat first.**
- **Why:** this is the cheapest experiment on the list. **No adapter is needed:** a plugin option that re-runs a
  contiguous block of whole 4-layer groups (for example L16-19 like XpressAI, or a 24-35-style block from RYS II), each
  repeat bound as an extra layer for its own GDN state and KV.
- **Evidence:** public results for this family say a mid-stack repeat helps math and reasoning probes without training,
  and that single-layer or misaligned repeats do nothing or hurt.
- **Cost:** it is dense, so a 4-layer repeat is +6% compute and +1 KV layer per group. A sweep fits on one card (17 GiB
  IQ4R-L).
- **Risk:** gains are small and noisy, and fine-tunes (Hemmingway) may lose. Treat it as a measurement project
  (paired eval), not a feature.
- A trained adapter (the QFN recipe at 27B scale) would be the follow-up, but none exists publicly.

**3. Qwen3.6-35B-A3B on stock `qwen35moe`: LoopedPhai adapter, transfer test.**
- **Why:** a published adapter exists for this exact architecture (L16-27 of 40 ×T, 6.5M params, vLLM plugin as the
  reference). It is GDN-hybrid like QFN, so the per-pass state design from the qwen4exp spike carries over almost
  unchanged: GDN state plus a QSA-like KV per pass, experts reused. The container is small (35 GiB), so the work fits at
  TP1/TP2.
- **Drawbacks:** the adapter was trained on the Phai-A1 fine-tune, not stock Qwen3.6-35B-A3B. Its only quality evidence
  is held-out loss, and the author warns other fine-tunes may get worse. Expect T=2 on stock weights to be a coin flip
  until measured.
- Lower priority than #1 because the payoff evidence is thin. Higher than GLM-5.3-Flash and Hy4-Flash because those have
  no adapter at all and carry MLA latent KV per pass.

**Honourable mentions.**
- **QFN variants (Swift-1.5, davetha uncensored):** zero extra engineering once the looped qwen4exp plugin exists, so
  they are the cheapest follow-on tests (paired eval of T=1 against T=2 on each).
- **Inkling-2-Mini:** already looped. The only experiment there is untrained T≠3, which the release does not support.
