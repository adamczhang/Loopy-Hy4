# Loop adapter trainer

The trainer supports frozen Qwen2.5, Moonlight and Hy4-flash decoders. The Qwen2.5-0.5B configs use core
layers 8–15 and coda LoRAs on 16–19. The test suite builds tiny Qwen2 models
from random weights, including a temporary offline checkpoint for the CLI test.

From the trainer worktree, set up the worktree-local CPU test environment:

```sh
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv .venv
uv pip install --python .venv/bin/python --index pytorch=https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip install --python .venv/bin/python -e 'trainer[test]'
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 .venv/bin/python -m pytest trainer/tests
```

For the later GPU smoke run, install the appropriate ROCm PyTorch build. The
following command uses the local Qwen2.5 weights, whose path and revision are in
the config. Supply a training JSONL shard tokenized for that model. Each row
contains `ids`, `length`, `prompt_len`, `teacher_span`, and `loss_mask`;
the trainer slices away padding before running the model.

```sh
.venv/bin/loop-trainer train --config trainer/configs/qwen2.5-0.5b-t2.json \
  --data train.jsonl --steps 10 --checkpoint run/step-10.pt
.venv/bin/loop-trainer export --checkpoint run/step-10.pt --output run/ckpt_final.safetensors
```

Resume an intermediate checkpoint on the same shard with `--resume` and
the original total `--steps` value to preserve the cosine schedule. Training
writes intermediate checkpoints every 25 steps by default. Set
`checkpoint_every` in the JSON config or override it with `--checkpoint-every`. Export reads the adapter checkpoint and produces both
`ckpt_final.safetensors` and `ckpt_final.json`. The Qwen2 tensors use the same
key scheme as the Hy4 contract, scaled to the Qwen2 projection and stream widths.

Moonlight uses `trainer/configs/moonlight-16b-a3b-t2.json`, with core
layers 9–17 and coda LoRAs on 18–23. It uses the released DeepSeek-V3
decoder so gradients flow through the routed experts.

The Hy4 MI300X config uses core layers 11–20 with the layer 11 Engram
in the anchor. Build the Hy4 cache before training:

```sh
loop-trainer cache --config trainer/configs/hy4-flash-fp8-mi300x.json \
  --data train.jsonl --cache-dir anchors
loop-trainer train --config trainer/configs/hy4-flash-fp8-mi300x.json \
  --data train.jsonl --cache-dir anchors --steps 150 --checkpoint run/hy4.pt \
  --checkpoint-every 25 --min-tokens-per-second 200
```

Hy4 uses the text-layer components from Transformers PR #50903 with the
Apache 2.0 notice in `hy4_layers.py` and `LICENSE-APACHE`. The entry, mixers,
LoRAs and grouped FP8 expert kernel are adapted from loopedqwen-next under MIT.

The optimizer accepts an `optimizer` config object with `learning_rate`,
`lora_lr`, `gate_lr_mult`, `weight_decay`, `warmup_steps`, `min_lr_ratio`,
`gate_clip_norm`, and `lora_clip_norm` overrides. Hy4 samples 2 or 3 passes
per optimizer step. `loop.train_passes` controls the choices.

The stop guard uses assistant thinking positions. Hy4 derives them from
the opening and closing markers in rows with `think: true`. A shard may
instead supply a predictor-aligned `think_mask` with the same width as
`ids`. Retention rows default to a KL weight of 1.0.
