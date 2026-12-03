# Loop adapter trainer

Stage 1 wraps a frozen Qwen2.5 decoder. The Qwen2.5-0.5B configs use core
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

Resume on the same shard with `--resume run/step-10.pt` and a higher total
`--steps` value. Export reads the adapter checkpoint and produces both
`ckpt_final.safetensors` and `ckpt_final.json`. The Qwen2 tensors use the same
key scheme as the Hy4 contract, scaled to the Qwen2 projection and stream widths.
