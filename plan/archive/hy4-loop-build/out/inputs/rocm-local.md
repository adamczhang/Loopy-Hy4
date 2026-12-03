# PyTorch training on our 4× R9700 (gfx1201, RDNA4) with ROCm 10.2

trainer-scout, 2026-12-02. Desk check only. Nothing installed and no GPU work, except that the existing ComfyUI venv
was imported to read `torch.__version__` and `torch.cuda.is_available()`.

## Verdict

**Yes for the warm-up phase.** Supported wheels exist for exactly our stack: **torch 2.15.0+rocm10.2.0, cp314, linux,
with a gfx1201 device package, plus Triton 3.9.0 for rocm10.2**, on AMD's `whl-next` index. A torch 2.14 + ROCm 10.1
build is already installed and sees the cards. bf16 training with eager PyTorch + Triton kernels is the expected path.
bitsandbytes is not on AMD's index. Its PyPI builds list gfx1201 only up to ROCm 10.0.0, so on 10.2 it is unverified; 4-bit experts would more safely use our own Triton dequant kernel, as loopedqwen-next already has for FP8. FP8 matmul on gfx12: see §3.

## 1. What is installed now (read only)

| Venv | torch | HIP | GPU arch list | Notes |
|---|---|---|---|---|
| `/home/adam-zhang/ComfyUI/.venv` (Python 3.13) | **2.14.0+rocm10.1.0** | 7.16.26385 | includes **gfx1201**, gfx1200, gfx942, gfx950, gfx1250 | `torch.cuda.is_available()` = True. AMD "device" packages `amd_torch_device_gfx1201`, `rocm_sdk_core/libraries`. **No Triton installed.** Installed from `https://stable.repo.amd.com/rocm/whl-next/` (ComfyUI `README.md:241`) |
| `/Projects/voice-keys/.venv` (Python 3.12) | 2.15.0+cpu | - | - | CPU only |
| system `python3` 3.14 | none | - | - | - |

System ROCm: `/opt/rocm/core-10.2` reports `10.2.0`.

## 2. Wheel indexes (listed with `uvx pip index versions`, Python 3.14, 2026-12-02)

AMD `https://stable.repo.amd.com/rocm/whl-next/` (serves `.../rocm/pytorch/whl-next/<pkg>/`):

| Package | Versions for cp314 |
|---|---|
| `torch` | **2.15.0+rocm10.2.0**, 2.15.0+rocm10.1.0, 2.14.0+rocm10.{2,1,0}, 2.13.0+rocm10.{2,1,0}, 2.12.0+rocm10.{1,0}, 2.11.0+rocm10.0 |
| file seen | `torch-2.15.0+rocm10.2.0-cp314-cp314-linux_x86_64.whl` |
| `amd-torch-device-gfx1201` | same versions as torch (2.15.0+rocm10.2.0 newest) |
| `triton` | **3.9.0+git0a6e13e6.rocm10.2.0**, 3.9.0 rocm10.1, 3.8.0 rocm10.{1,0} |
| `rocm-sdk-device-gfx1201` | 10.2.0, 10.1.0, 10.0.0 |
| `bitsandbytes` | **not on the index** |
| others present | `apex`, `jax-rocm10-plugin/pjrt`, `rocm-profiler`, torchvision/torchaudio |

Upstream `download.pytorch.org` (web-facts §4): **no stable rocm10.2 index** (403). The newest stable is **2.15.0+rocm10.0** (cp314). The nightly `rocm10.2` index has 2.17.0.dev20261202 with cp314 wheels. `repo.radeon.com/rocm/manylinux` stops at rocm-rel-7.2.4 (no cp314). ROCm 10.2.0 (2026-11-18) release notes list R9700/gfx1201 with PyTorch 2.15.0, Python 3.11-3.14. **AMD's `whl-next` is the index to use.** Install recipe for later, with the PM's go, into
a project venv: `uv venv` inside the project, then
`uv pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" triton==3.9.0+git0a6e13e6.rocm10.2.0`
(extra name per ComfyUI's `[device-all]` pattern; check it).

## 3. Precision support on RDNA4 for training

- **bf16:** native WMMA on gfx12. AMD spec: 191 TFLOPS dense FP16/BF16 matrix per R9700.
- **FP8 (E4M3/E5M2):** the R9700 has FP8 WMMA (383 TFLOPS dense, AMD spec), in the OCP `e4m3fn` format that the
  Hy4/Qwen checkpoints use. MI300X uses `fnuz`. For the warm-up we do not need FP8 math: loopedqwen-next dequantises FP8
  to bf16 tiles inside its Triton kernel, which only needs Triton's fp8→bf16 conversion on gfx1201. `torch._scaled_mm` with OCP e4m3 **tensorwise** scaling is treated as supported on gfx120x. Row/block-wise FP8 in hipBLASLt is TN-only, and no gfx12 FP8 addition appears in the ROCm 10.2 notes; **128×128 block FP8 GEMM on gfx1201 is unconfirmed**. ROCm TransformerEngine FP8 autocast asserts gfx94x/95x only (TE #359). Triton dequant-to-bf16 avoids all of this.
- **4-bit:** no bitsandbytes on ROCm/RDNA4 from AMD's index, so a Triton int4 dequant kernel would be ours to write.
  Not needed for Moonlight (bf16 fits on 2 cards).

## 4. Known gfx1201 training issues

From `web-facts.md` §4 (pytorch/pytorch issues):
- **#204212 OPEN:** `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` silently overwrites live tensors after allocator churn on gfx1201. **Do not set it.**
- #199265 (closed 2026-10-05): LayerNorm/RMSNorm backward dropped odd-indexed weight grads on gfx1201. It matters only for trainable norms (our adapter's own RMSNorms). Confirm the fix is in the wheel with a one-line grad test.
- #201476 (closed 2026-10-28): SDPA memory-efficient backend gave wrong fp32 results on gfx1201. Use bf16, or test.
- Prior art on these exact cards: `markldn/looped-qwen38-amd` (QFN loop adapter on RDNA4/HIP) and `markldn/looped-qwen38-rocm` (looped Qwen3.8-27B on an R9700, vLLM). Both are inference, but they show the loop math running on gfx1201.

Practical risks for us:
- loopedqwen-next's Triton grouped GEMM is gated on `tensor.is_cuda` (`h200_kernels.py:563-569`), which is also
  True on ROCm, so it will run there. It is enabled only for block-scaled FP8 weights; bf16 experts (Moonlight) take
  the per-expert PyTorch fallback, which is slower but correct. Its block sizes and `num_warps` are tuned for
  Hopper and will likely need retuning for RDNA4's wave32.
- Flash attention on gfx12: if SDPA's flash/efficient backend is missing, attention falls back to the math kernel.
  At 2k sequences that is fine for memory with per-layer checkpointing.
- Multi-card: the warm-up uses a pipeline split (one card active at a time), not NCCL/RCCL collectives, which
  avoids RCCL on consumer PCIe topologies.

## 5. Hy4 itself on these cards

Not practical for training (FEASIBILITY 3b): core + coda L14-41 need 101.5 GB of FP8 experts alone (`calc.out`),
more than the 128 GB total minus activations and the ~4-way split overhead, and no bitsandbytes. Two local uses that do
fit: (1) **tiny random-init Hy4 config** tests for the port (CPU or one card); (2) optionally, the prelude/anchor
producer for L0-13 (about 47 GB FP8 experts + Engram) across 2-3 cards. data.md §4 explains why making the cache on the
rental is cheaper than uploading it.
