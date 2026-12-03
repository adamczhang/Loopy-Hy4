# AMD Developer Cloud credit: project text to paste

Drafted by the PM, 2026-12-02. Edit freely; nothing here is personal. Use the short version if the form has a
small box, the long one otherwise. The bracketed line is optional: keep it only if you are happy to publish.

## Short version (about 60 words)

Training a small "looped-depth" adapter for Tencent's open-weight Hy4-flash mixture-of-experts model on a single
MI300X with PyTorch on ROCm. The base model stays frozen (FP8, converted to the MI300X's fnuz format); only a
~65M-parameter adapter (entry gate, mixers, rank-16 LoRAs) is trained by distillation, so the model can re-run a
block of its middle layers for better reasoning.

## Long version (about 150 words)

I am training a looped-depth adapter for Tencent's open-weight Hy4-flash mixture-of-experts model. A loop re-runs a
block of the model's middle layers a second time per token; a small trained adapter teaches the frozen model to use
that extra pass. The recipe follows two public results on other models (Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash).

The work suits one MI300X: the frozen FP8 base (converted from e4m3fn to the MI300X's fnuz format) plus training
state needs about 112 GB of memory, which fits the 192 GB card. Only a ~65M-parameter adapter is trained (entry gate,
mixers, rank-16 LoRAs), by distillation from the model's own verified answers, with PyTorch on ROCm. The plan is a
150-step pilot to measure speed and loss, then a 1,200-step run. The adapter is then served locally on AMD Radeon AI
PRO R9700 cards.

[Optional: I plan to share the trainer code and the results.]
