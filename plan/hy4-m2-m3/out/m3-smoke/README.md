# m3-smoke: first real training on ROCm (plan.md M3 steps 1-3)

2026-12-03. Runs: 08:10-08:43 AM CT (venv, data, Qwen train, resume, export) and 9:59-10:03 AM CT after the
resume (peak memory, m350 layer 11). Card: **HIP 2 = bus 0000:09:00.0** (sysfs `card3`), one card, every GPU step
under `heavy.lock`. Engine: none. Neither step needs Radiance; the fork was not used. No ROCm failures.
GPU time used: about 40 min of the 4 h budget.

## 1. Venv (`trainer/.venv`, caches in `trainer/.cache`)

`install.sh` / `install.log`: `uv venv` (CPython 3.13 in the venv), AMD index `https://stable.repo.amd.com/rocm/whl-next/`,
`torch[device-gfx1201]==2.15.0+rocm10.2.0` (HIP 7.17.26434), `triton==3.9.0+git0a6e13e6.rocm10.2.0`,
transformers 4.57.6, safetensors 0.8.0, numpy 2.5.5, trainer `-e .[test]`, `loop_data` requirements.
`expandable_segments` is never set. Set `TRITON_DEFAULT_FP_FUSION=1` to silence the Triton 3.9 warning (the default is unchanged).
RMSNorm/LayerNorm gradient check on the card vs CPU (`logs/rmsnorm_grad.log`): no zeroed odd lanes,
F32 max rel err 0, BF16 LayerNorm 0.0043.

## 2. Qwen2.5-0.5B smoke train (trainer as on `main`, `d000202` + `ffd2a00`)

- **Config** `qwen-smoke.json`: core 8-16, coda LoRA 4, rank 16, entry/mixer 128, `train_passes [2,3]`, KL 0.2,
  stop 0.15, seq 2048, lr 1e-4, checkpoint every 50.
- **Data (the real `loop_data` pipeline, no Radiance):** a Qwen2.5-0.5B-Instruct HF-transformers bf16 teacher on
  the card (`scripts/teacher_server.py`, OpenAI-compatible) → `loop_data collect` (1,157 rows, 0 failed) → verify
  (512) → tokenize → `data/shards/` **509 rows, 300k active tokens** (chat 251k, math 48k, science 0.7k).
- **Loss falls** (`logs/analysis.txt`, run A, 400 steps). Per-step loss mixes CE rows and KL rows, so it is noisy.
  The clean curve is a fixed set (`scripts/eval_ce.py`): mean CE on the shard's 104 SFT rows (training rows,
  not held out).

  | checkpoint | init | 50 | 100 | 200 | 300 | 400 |
  |---|---|---|---|---|---|---|
  | CE, T=2 | 0.1655 | 0.1287 | 0.1282 | 0.0971 | 0.0852 | **0.0820** |
  | CE, T=3 | 0.1655 | 0.1299 | 0.1293 | 0.0976 | 0.0864 | **0.0832** |

  Base at T=1: 0.1655. At init, T=2 and T=3 equal T=1 exactly (the zero-init adapter is an identity).
- **Checkpoint, kill, resume:** run B is the same run, SIGKILLed right after the step-200 checkpoint (it died at step
  205), then `--resume final-step-200.pt` to 400. B1 matches A on steps 1-200 with max abs diff **0**. B2 matches A on
  steps 201-400 with max rel diff **0** in loss, CE, KL and both grad norms, and the same T draws. The curve continues
  bit for bit.
- **Export and re-load:** `loop-trainer export` → `runs/A/ckpt_final.safetensors` (362 tensors), then `load_adapter`
  into a fresh runner (`logs/roundtrip.log`): **0 tensor mismatches**, logits identical at T=2 and T=3, and all 362
  tensors moved from init (trained vs init logit max abs 2.9 at T=2, 5.4 at T=3).
- **T sampled from {2,3}:** both run. Run A drew T=2 203 times and T=3 197 times.
- **Speed and memory** (rerun at 10:00 AM, `logs/train_peak.log`, 150 steps):

  | T | s/step | tok/s |
  |---|---|---|
  | 2 | 0.557 | 4,313 |
  | 3 | 0.719 | 3,404 |

  Peak torch allocated **1.38 GiB** (reserved 1.55). Card VRAM peak from sysfs: **2.13 GiB**.

## 3. m350 RAD path on GPU, layer 11 (smoke, not parity)

`scripts/rad_layer11.py trainer/configs/hy4-flash-m350-mi300x.json --tokens 256` (`logs/rad_layer11.log`).

- **Verify off:** the PM's `sha256sum` (`out/pm/m350-sha256.txt`, 08:09) matches the config digest, but it left no
  trainer marker in `state/rad-verified/`, so the script opens the file without a digest. A `--verify` run would
  hash all 139 GB.
- **Method:** Hy4 backend on meta. Loaded token_embd and layer 11 (trunk, Engram lookup and projections, routed
  experts through `RadWeightProvider`) to the card: 1.5 s, 40 decode calls, 1.04 GiB. One random 256-token row
  through `run_layer(11)` under non-reentrant checkpointing (as in training), then backward of mean(out²).
- **Result:** output and input gradient finite in both trials (out absmax 7.5, grad absmax 5.8e-3, identical
  across trials).

  | per layer-11 visit | trial 0 | trial 1 |
  |---|---|---|
  | forward | 10.09 s, of which decode 9.22 s (322 calls) | **6.91 s**, of which decode 6.85 s |
  | backward (recompute + grad) | 16.05 s, of which decode 15.61 s (644 calls) | **19.33 s**, of which decode 19.15 s |

  So decode is about **21-30 ms per call** and about **7-9 s per forward visit**; the GPU math is under 0.3 s. The
  CPU decoder used every thread (top: 3,180% CPU).
- **Memory:** peak torch allocated **1.41 GiB** (base 1.05, reserved 1.48). Card VRAM peak from sysfs: 2.08 GiB.
  One card holds a layer visit easily.
- **What it would take:** memory is not the limit, the CPU decoder is. Estimate for one 256-token step at T=2 (core
  11-20) with decode-per-visit: about 52 forward visits × 7 s plus about 41 backward visits × 17 s, which is
  **about 17 min per step**. Training on m350 needs either the GPU decoder (m3-triton) or the weights decoded once
  and kept resident. Decoded bf16 does not fit one 32 GiB R9700. It fits the MI300X 192 GB pilot only as the
  quantized m350 file (139 GB) plus a GPU decode kernel, so the m3-triton decoder is on the pilot's critical path.

## Files

`scripts/` (train_smoke.sh, resume_gpu.sh, analyze.py, eval_ce.py, roundtrip.py, train_peak.py, rad_layer11.py,
teacher/collect/verify helpers), `logs/` (all runs, vram CSVs), `runs/A` (400-step checkpoints and export), `runs/B`
(kill/resume), `runs/P/final.pt` (peak rerun), `data/` (pool → shards). Change to a project file: none.
`rad_layer11.py` (mine) now skips the digest unless `--verify`.
