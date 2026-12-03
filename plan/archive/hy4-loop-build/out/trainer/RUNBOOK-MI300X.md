# Hy4-flash loop adapter pilot on one MI300X

The pilot is steps 1–150 of the 1,200-optimizer-step schedule. The step-150
checkpoint is an intermediate evaluation point with a learning rate
intentionally at about 97% of peak. The pilot uses about 32,768 active tokens per step, T sampled from 2 and 3,
two pass/remaining slots, a 2,048-token context limit, core layers 11–20 and coda LoRA on 21–28. The
checkpoint uses the Engram at layer 11 once, in the cached anchor. The $100
limit includes compute, storage and transfer across all attempts. The actual
GPU kernel, model load, and throughput are pilot pre-flight checks.

## 1. Prepare inputs and start the rental clock

Have the approved trainer checkout, the Hy4-tokenized shard directory and
its manifest ready before creating the host. Use the data team's row
format. The trainer selects only manifest shards marked train. Prepare a local project
directory on the mounted LAB drive to receive the artifacts.

Use one MI300X with 192 GB HBM, an Ubuntu 24.04 image with a compatible AMD
host driver and Docker, and a mounted NVMe scratch volume with at least
600 GB free. Provision at least 32 GiB host RAM and prefer 64 GiB or more for
filesystem cache. The Engram mappings use disk-backed virtual memory and
copy out only requested rows. DigitalOcean lists a 1-GPU shape with 240 GiB RAM and 5 TiB NVMe
scratch at a listed $2.59/h. Check the actual quote, scheduled expiry and any
transfer costs when provisioning. Start the 3-hour clock when billing starts.
Set a spend alert and an external destroy deadline using
`(remaining budget - transfer/storage reserve) / quoted hourly rate`. At
$2.59/h with a $10 reserve and $100 remaining, the outer deadline is 34.7 h.
The startup and throughput stops apply much earlier.
[Shape](https://docs.digitalocean.com/products/droplets/details/features/) ·
[Pricing](https://docs.digitalocean.com/products/droplets/details/pricing/)

Confirm scratch via `findmnt /scratch` and `df -h /scratch`, and host RAM via
`free -h`. If the
provider mounts scratch elsewhere, adjust the host bind mount while keeping
the container path `/scratch`. Put the checkout in
`/scratch/loop-pilot/repo` and the shard directory and its manifest in
`/scratch/loop-pilot/data/shards`. Estimated time is 10–30 min for host
verification and image pull. Use a pilot manifest with at most 5.2M active
training tokens. Check this before the rental and regenerate a smaller
pilot shard set if needed. Preserve the associated tokenizer files.

```sh
python3 - /path/to/shards/manifest.json <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    manifest = json.load(f)
tokens = sum(s["active_tokens"] for s in manifest["shards"] if s["split"] == "train")
assert 0 < tokens <= 5_200_000, tokens
print(tokens)
PY
```

## 2. Start the pinned AMD container

Use AMD's documented Ubuntu 24.04 / Python 3.12 image with ROCm 7.2.4 and
PyTorch 2.9.1. Use the ROCm Triton shipped with the image and record its exact
build with the image digest. [AMD PyTorch container](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/3rd-party/pytorch-install.html#docker-image-support)

Start or reattach to a host tmux session with `tmux new-session -A -s hy4-pilot`
before entering the container. The shell and training process then survive
an SSH disconnect.

```sh
image=rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1
docker pull "$image"
docker image inspect --format '{{index .RepoDigests 0}}' "$image"
docker run --rm -it --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  -v /scratch:/scratch -w /scratch/loop-pilot/repo "$image"
```

Inside the container, install the trainer against the image's PyTorch. Put
model, Python package and Triton caches on scratch.

```sh
set -euo pipefail
pilot=/scratch/loop-pilot
mkdir -p "$pilot"/{out,hf-cache,triton-cache,pip-cache}
export HF_HOME="$pilot/hf-cache" TRITON_CACHE_DIR="$pilot/triton-cache"
export PIP_CACHE_DIR="$pilot/pip-cache" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -m venv --system-site-packages "$pilot/.venv"
source "$pilot/.venv/bin/activate"
python -m pip install 'transformers==4.57.6' 'safetensors==0.8.0' 'pytest>=8'
python -m pip install --no-deps -e trainer
python - <<'PY' | tee "$pilot/out/runtime.log"
import torch, transformers, triton
print(torch.__version__, torch.version.hip, transformers.__version__, triton.__version__)
assert torch.version.hip and torch.cuda.device_count() == 1
device = torch.cuda.get_device_properties(0)
print(device)
assert "gfx942" in device.gcnArchName and device.total_memory >= 185 * 2**30
sample = torch.full((2, 96), 0.003, device="cuda", dtype=torch.bfloat16)
default = torch.nn.functional.rms_norm(sample, (96,))
fp32_eps = torch.nn.functional.rms_norm(sample, (96,), eps=torch.finfo(torch.float32).eps)
torch.testing.assert_close(default, fp32_eps, atol=0, rtol=0)
PY
```

## 3. Download the FP8 snapshot to scratch

Use the same revision as `trainer/configs/hy4-flash-fp8-mi300x.json`. Budget
287 GB (148 shards). Allow 5–10 min at 0.5–1 GB/s or about 48 min at 100 MB/s.
The serving container is a separate base and cannot replace the FP8
checkpoint. [Tencent FP8 snapshot](https://huggingface.co/tencent/Hy4-flash-FP8/tree/8ae0de2741c06143d5f6132f980c52cc46abf287)

```sh
cfg=trainer/configs/hy4-flash-fp8-mi300x.json
weights="$pilot/weights/hy4-flash-fp8"
hf download tencent/Hy4-flash-FP8 \
  --revision 8ae0de2741c06143d5f6132f980c52cc46abf287 --local-dir "$weights"
python - "$weights" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
shards = set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())
assert len(shards) == 148
assert all((root / name).is_file() and (root / name).stat().st_size for name in shards)
print(f"{len(shards)} shards, {sum((root / name).stat().st_size for name in shards) / 1e9:.1f} GB")
PY
export HF_HUB_OFFLINE=1
```

## 4. Pre-flight FP8 and build the prelude cache

Run the CPU suite first. Then exercise the aligned grouped Triton kernel on
one small FNUZ bank and compare its forward, input gradient and routing
gradient with the CPU reference. The test uses FP32 inputs for a numerical
comparison, then runs the same kernel in BF16 to exercise pilot precision.
Allow about 5 min including JIT compilation.

```sh
python -m pytest trainer/tests | tee "$pilot/out/tests.log"
python - <<'PY' | tee "$pilot/out/fp8-preflight.log"
import torch
from loop_trainer.fp8 import FrozenFP8GroupedMoEFn, HAS_TRITON, to_e4m3fnuz

assert HAS_TRITON
torch.manual_seed(4)
indices = torch.stack((torch.arange(128) % 4, (torch.arange(128) + 1) % 4), dim=1)
gate, gs = to_e4m3fnuz(torch.randn(4, 256, 128).to(torch.float8_e4m3fn), torch.full((4, 2, 1), 0.1))
down, ds = to_e4m3fnuz(torch.randn(4, 128, 128).to(torch.float8_e4m3fn), torch.full((4, 1, 1), 0.1))
source = torch.randn(128, 128)
routing = torch.rand(128, 2)

def probe(device, dtype):
    x = source.to(device=device, dtype=dtype).requires_grad_()
    w = routing.to(device).requires_grad_()
    y = FrozenFP8GroupedMoEFn.apply(x, w, *(t.to(device) for t in (indices, gate, gs, down, ds)), 10.0)
    dx, dw = torch.autograd.grad(y.float().square().mean(), (x, w))
    return tuple(t.detach().float().cpu() for t in (y, dx, dw))

cpu = probe("cpu", torch.float32)
gpu = probe("cuda", torch.float32)
torch.testing.assert_close(gpu, cpu, atol=8e-4, rtol=5e-3)
bf16_cpu = probe("cpu", torch.bfloat16)
bf16_gpu = probe("cuda", torch.bfloat16)
torch.testing.assert_close(bf16_gpu, bf16_cpu, atol=2e-2, rtol=3e-2)
print("GPU FP8 forward, input gradient and router gradient agree with the CPU reference")
PY

data="$pilot/data/shards"
anchors="$pilot/anchors"
loop-trainer check-hy4-reference --config "$cfg" --data "$data" \
  | tee "$pilot/out/pr-t1-parity.log"
loop-trainer cache --config "$cfg" --data "$data" --cache-dir "$anchors" \
  | tee "$pilot/out/cache.log"
```

The PR probe compares T=1 final normalized hidden states for up to 512
tokens from the first training row against the vendored dense text
forward from pinned PR 50903. It shares the frozen decoder modules but
computes masks, positions, Engram placement and stream expansion separately.
BF16 uses `atol=0.002, rtol=0.008`. This one-shot job loads the full text
tower, then exits before caching. Budget 5–15 min for load and probe.

The cache job runs layers 0–10, applies layer 11's Engram before saving the
anchor, and saves the token-derived lookup rows for Engram at layers 21 and
31. The Engram tables use read-only file mappings. Only gathered rows
become owned CPU tensors. The cache is keyed by the active token
IDs. With BF16, allow roughly 30.7 KB per active token, or 154 GB for 5M
tokens. Cache load and production are estimated at 15–45 min and depend on
scratch random reads and GEMM throughput. Rerunning with the same config
reuses existing rows. Preserve the manifest and shard order for resume. The parity, cache and train commands verify
tokenizer hashes, shard counts, and stop and pad IDs before loading weights.
The default KL scope is the teacher answer, including retention rows.

## 5. Train and apply the stops

Training reloads only layers 11–41 plus the final head. The first cached
batch of a fresh run compares T=3 against T=1, then checks finite
logits before the first optimizer step. If BF16 hidden-state equality fails,
the CLI logs the maximum hidden delta and accepts a mean logits KL below 1e-5. Monitor `amd-smi metric` separately and
record peak HBM. Expect roughly 112 GB of packed expert weights, plus scales,
non-expert weights, head, optimizer and activations.

```sh
loop-trainer train --config "$cfg" --data "$data" --cache-dir "$anchors" \
  --steps 1200 --stop-after 150 --checkpoint "$pilot/out/hy4.pt" --checkpoint-every 25 \
  --min-tokens-per-second 200 | tee "$pilot/out/train.log"
```

- Stop and tear down if training has not started within 3 h of rental.
  The first completed optimizer step with a finite loss is the operational
  signal. A failed GPU check, NaN, or OOM blocks the pilot until diagnosed.
- Stop if the aggregate rate for the first ten steps of this process
  is below 200 active tokens/s. On a resumed attempt the window begins
  at the first resumed step. A nominal 32,768-token step takes 164 s
  at that floor. The CLI excludes parity warm-up and logs measured tokens,
  seconds, rates, sampled T and both gradient norms.
- At 500–1,000 tok/s, 150 nominal steps take about 1 h 22 min to 2 h 44 min.
  At the floor they take about 6 h 50 min, plus up to 6% for complete-document
  overshoot. Allow about 1–2¼ h for setup, parity and caching on a healthy host, and 10–20
  min for transfer and teardown. At the listed compute rate, that gives
  roughly $7–13 for the faster case and up to about $25 near the floor,
  excluding storage/transfer charges and failed attempts. These are scenario
  estimates. The GPU path has yet to be timed.
- Save steps 25, 50, 75, 100, and 125 as `hy4-step-N.pt`, and step 150 as
  `hy4.pt`. Copy checkpoints and logs to the approved receiver as they
  arrive. Resume only on the same data and cache using `--resume` and the
  original horizon, `--steps 1200`. Keep `--stop-after 150` for a pilot retry
  or increase it for an approved continuation. When nearing a time or spend
  deadline, export the latest complete checkpoint and end the rental.

## 6. Export, copy back and tear down

Export the final checkpoint. After an early stop, set `HY4_CHECKPOINT`
to the absolute path of the latest verified interim checkpoint. Keep the paired sidecar with the safetensors payload.

```sh
checkpoint="${HY4_CHECKPOINT:-$pilot/out/hy4.pt}"
loop-trainer export --checkpoint "$checkpoint" --output "$pilot/out/ckpt_final.safetensors"
cd "$pilot/out"
sha256sum ckpt_final.safetensors ckpt_final.json > SHA256SUMS
```

Pull `ckpt_final.safetensors`, `ckpt_final.json`, `SHA256SUMS`, the training
config, trainer revision, dataset manifest and logs over SSH to the approved
local project directory. Verify `sha256sum -c SHA256SUMS` on the receiver
before destroying the rental. Preserve the optimizer checkpoint if a resumed
pilot has been approved. Destroy the instance and any retained storage
through the provider console. Confirm billable resources have cleared.
