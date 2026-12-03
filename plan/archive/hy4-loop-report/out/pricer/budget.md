# What $100 buys for a Hy4-flash loop-adapter pilot

Prices are from `prices.md` (read 2026-12-02). Every speed and time figure here is an **estimate**, and the
arithmetic is shown with it. The step-time range comes from the earlier study (FEASIBILITY.md 3b: 40-100 H200-hours
for 1,200 distillation steps), which nobody has measured. Measuring it is the pilot's job.

## 1. GPU-hours per $100 at the cheapest credible single-GPU offers

| GPU | Provider (tier) | $/h | Hours for $100 | Notes |
|---|---|---|---|---|
| H200 141 GB | **RunPod Community** | 3.59 | **27.9** | fixed list price, per-second billing |
| H200 141 GB | Vast.ai H200 NVL (lowest verified host) | 3.48 | 28.7 | marketplace; only 10 offers, median $4.00 (25 h) |
| H200 141 GB | DigitalOcean | 4.47 | 22.4 | 720 GiB + 5 TiB disk and 240 GiB RAM included |
| H200 141 GB | Hyperbolic / Modal / Prime | 4.49-4.92 / 4.99 / 5.48 | 20.3-22.3 / 20.0 / 18.2 | |
| **MI300X 192 GB** | **DigitalOcean** | 2.59 | **38.6** | 1x droplet; disks included; 5-min minimum |
| MI300X 192 GB | Hot Aisle (1x VM) | 2.99 | 33.4 | 12 TB NVMe included; per-minute billing |
| MI300X 192 GB | AMD Developer Cloud credit | $100 free | about 38.6 more | if granted (application, 30-day expiry); 38.6 assumes DO's rate |
| RTX PRO 6000 96 GB | Vast.ai (median) / RunPod Community | 1.47 / 1.69 | 68 / 59 | |
| 8x H200 node | CoreWeave spot (cheapest node) | 23.68 per node | 4.2 node-hours | no fit for this budget |

At today's prices the study's full Stage 1 (40-100 H200-hours) costs **$144-359** at $3.59/h, not "$200-600". Its
20-50 h of evals add $72-180.

## 2. Costs beyond the GPU

**Weights to move** (Hugging Face API file list, read 2026-12-02):
- `tencent/Hy4-flash-FP8`: **287.1 GB** in 148 safetensors shards. **126.7 GB of it is 4 Engram-only shards** (the
  Engram tables in bf16), so everything except Engram is 160.4 GB.
- `tencent/Hy4-flash` (bf16): **440.5 GB**.
- From `model.safetensors.index.json`, the shards that hold layers 14-41, lm_head and the drafter come to 113.1 GB.
  Adding the Engram tables at layers 21 and 31 brings it to 176.4 GB. A prelude cache needs layers 0-13 as well,
  so in practice we download the whole FP8 repo.

**Download time** (1 Gbit/s = 0.125 GB/s = 450 GB/h):

| Data | 1 Gbit/s | 5 Gbit/s | GPU cost at $3.59/h, idle meanwhile |
|---|---|---|---|
| FP8 repo, 287.1 GB | 287.1 / 450 = 0.64 h (38 min) | 7.7 min | $0.46-2.29 |
| FP8 layers 14-41 subset, 113.1 GB | 15 min | 3 min | $0.18-0.90 |
| bf16 repo, 440.5 GB | 0.98 h (59 min) | 11.7 min | $0.70-3.51 |

Vast's H200 hosts reported a median download of about 9 Gbit/s; Hugging Face's own throughput per machine is the
likely cap. To avoid paying GPU rates while downloading, put the weights on a network volume from a CPU pod first
(RunPod network volume: $0.07/GB-month).

**Disk:** about 600 GB is enough: 287 GB of weights, 80-120 GB of prelude cache, plus checkpoints and logs.
- RunPod volume at $0.10/GB-month while running: 600 x 0.10 / 720 h = **$0.083/h**, or about $2 over a 24-hour
  pod life. Idle it is $0.20/GB-month (about $0.17/h, $4/day).
- DigitalOcean (H200 and MI300X droplets) and Hot Aisle include the disk.
- The output, a rank-16 adapter, is tens of MB, so egress is negligible (Vast hosts charge about $3.9/TB).

**Idle setup on the GPU** (estimate): environment and PyTorch install, the weight download, loading layers into
memory, and a smoke test of the transformers PR 50903 forward. That is about **1.5 h** if the trainer was already
dry-run at home, and several hours if it is debugged on the rented card. Debugging on a rented card is the largest
cost risk.

## 3. A pilot that fits $100 with a 25% margin

**Baseline: 1x H200 at RunPod Community, $3.59/h.**

| Line | Arithmetic | $ |
|---|---|---|
| Total budget | | 100.00 |
| 25% margin for mistakes (a relaunch, a debug hour), kept unspent | 0.25 x 100 | -25.00 |
| Disk, 600 GB for about 24 h | 600 x $0.10 / 720 x 24 | -2.00 |
| Setup: install, download 287 GB, load, smoke test | 1.5 h x 3.59 | -5.39 |
| Prelude cache precompute, layers 0-13 forward over about 2-3M tokens | 1.0 h x 3.59 (estimate) | -3.59 |
| Pilot eval: small paired probe, T=1 vs T=2 | 2.0 h x 3.59 | -7.18 |
| **Left for training** | 100 - 25 - 2 - 5.39 - 3.59 - 7.18 | **56.84** |
| **Training hours** | 56.84 / 3.59 | **15.8 H200-h** |

**Steps:** the study's range of 40-100 h per 1,200 steps is 2.0-5.0 minutes a step (0.033-0.083 h).
- Pessimistic: 15.8 / 0.0833 = **190 steps**. Optimistic: 15.8 / 0.0333 = **475 steps**.
- **Pilot to plan: 150 steps at 2k tokens** (a quarter of alesha's 600-step Stage 1a), time-boxed at 15.8 h. At the
  pessimistic rate 150 steps take 150 x 5 = 750 min = 12.5 h ($44.9), which leaves 3.3 h of slack inside the
  training line.
- **Stop rule:** measure the time of steps 1-10. If it is above 6 minutes a step, stop and re-plan, since 150 steps
  would then overrun. If it is at or below 2.5 minutes a step, the same 15.8 h runs up to about 380 steps.
- Reading of the margin: the table keeps the 25% unspent *and* counts setup, disk and eval separately (strict).
  A looser reading (25% margin covers setup and mistakes together) leaves (100 - 25 - 2 - 7.18) / 3.59 = 18.2 h
  after disk and eval, i.e. 220-545 steps.

**What the pilot gives:** a measured step time, which replaces the study's 2.5x-wide guess; a loss curve over 150+
steps; a tiny probe result; and a real cost for the full 1,200-step run.

## 4. Does an AMD MI300X change the picture?

Memory (estimate, from FEASIBILITY 2.1: 148.6B routed-expert parameters over 41 layers = 3.62B a layer):
- Layers 14-41 hold 28 x 3.62B = 101.5B expert parameters. That is **about 101.5 GB in FP8** or **about 51 GB in
  4-bit**, plus about 8 GB of bf16 trunk and 0.74 GB of lm_head (120,832 x 3,072 x 2 bytes).
- On an H200 (141 GB), FP8 needs about 110 GB, which leaves about 30 GB for activations at T=2-3 and 2k tokens.
  It fits, but tightly.
- On an MI300X (192 GB) there is about 80 GB of headroom. The Engram tables for layers 21 and 31 (2 x 31.7 GB bf16,
  or 2 x 15 GiB in E4M3) could even sit on the GPU, or stay in the 240 GiB of host RAM.

Money: the same $100 at DigitalOcean $2.59/h with disk included gives
100 - 25 - (1.5 + 1 + 2) h x 2.59 = 75 - 11.66 = **$63.34 for training, which is 24.5 MI300X-hours**. With the AMD
$100 credit (if granted) it is about **twice that**.

**Speed per hour is unknown.** My estimate is 0.5-1.0x an H200 for this PyTorch path, so 24.5 MI300X-hours equal
about 12-24 H200-hours, or 150-730 steps. Reasons it could be slower:
- MI300X uses FP8 `e4m3fnuz`, not the checkpoint's OCP `e4m3fn`. We would convert, or dequantize experts to bf16
  per expert.
- MoE, MLA and attention kernels are less tuned on ROCm.
- The loopedqwen FP8 trainer and the PR 50903 forward are written CUDA-first. I have not checked this in their code.

Verdict: the MI300X gives **about 1.5x the hours per dollar and removes the tight memory fit**. With the free AMD
credit it is the cheapest route. It also matches the owner's local ROCm stack, so a trainer debugged on the R9700s
carries over. The risk is porting work on ROCm.
- **If the trainer runs on ROCm locally, the MI300X is the better pilot card.**
- **If the trainer is CUDA-only, the H200 is the safer one.**

## 5. Could a 96 GB card (RTX PRO 6000) do it?

- **FP8 experts: no.** About 110 GB is needed, against 96 GB.
- **4-bit experts: yes on paper.** About 51 + 8 + 0.74 = **about 60 GB**, which leaves about 35 GB for
  activations. This is the route Jason Titus took for DeepSeek-V4.1-Flash (about $44, 96 GB, then an H200). It
  needs a custom 4-bit module for Hy4's 512-expert latent MoE, because no off-the-shelf path exists. That is extra
  engineering before any step runs.
- A 4-bit base is closer to the 3-bit u3 that we serve, which may even help the adapter transfer (unverified).
- Money: at $1.69/h (RunPod Community) training gets (75 - 4.5 h x 1.69 - 2) / 1.69 = **38.7 h**. My guess at its
  speed is 0.3-0.5x an H200, because its memory bandwidth is about 1.8 TB/s against 4.8 TB/s and dequantizing costs
  time. That makes it worth about 12-19 H200-hours, about the same as the H200 baseline.
- So a 96 GB card does not save money. It trades the dollars for more code. Use it only if the 4-bit expert module
  is wanted anyway.

## 6. Summary

| Route | Training hours inside $100 with a 25% margin | Planned steps (estimate) | Main risk |
|---|---|---|---|
| H200, RunPod Community $3.59 | 15.8 | 150 planned (190-475 possible) | tight fit in memory; CUDA only |
| MI300X, DigitalOcean $2.59 | 24.5 (about 49 with the AMD credit) | 150-730 | ROCm port, FP8 format |
| RTX PRO 6000, $1.69 | 38.7 (about 12-19 H200-equivalent) | about 145-570 | custom 4-bit expert code |
