# AMD Developer Cloud credit: project text to paste (updated 2026-12-03 for m350)

Program page: https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html (M0 research: $100 free
credit by application, 30-day expiry). Nothing here is personal. Use the short version for a small box.

## Short version (~60 words)

Training a small "looped-depth" adapter for Tencent's open-weight Hy4-flash mixture-of-experts model on one MI300X
with PyTorch and Triton on ROCm. The quantized base stays frozen and is decoded on the fly by Triton kernels; only a
~65M-parameter adapter (entry gate, mixers, rank-16 LoRAs) is trained, so the model can re-run a block of its middle
layers for better reasoning.

## Long version (~150 words)

I am training a looped-depth adapter for Tencent's open-weight Hy4-flash mixture-of-experts model. A loop re-runs a
block of the model's middle layers (11-20 of 42) a second or third time per token; a small trained adapter teaches the
frozen model to use the extra passes. The recipe follows public results on Qwen3.8-Flash-Next.

The work suits one MI300X: the frozen base is the same EXL3 quantization I serve locally, decoded on the fly by batched
Triton kernels (bit-exact against the reference decoder), and with training state it needs an estimated ~128 GB, which
fits the 192 GB card. Only a ~65M-parameter adapter is trained, by distillation from the model's own verified answers,
with PyTorch on ROCm. The plan is a 150-step pilot to measure speed and loss, then a 1,200-step run. The adapter is
served locally on four AMD Radeon AI PRO R9700 cards with the Radiance engine.

[Optional: I plan to share the trainer code and the results.]
