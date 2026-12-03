"""Container-side snapshot and ROCm checks for the Hy4 runbook."""
import json
from pathlib import Path
import sys


def weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    assert len(shards) == 148
    sizes = [(root / name).stat().st_size for name in shards]
    assert min(sizes) > 0
    print(f"{len(shards)} shards, {sum(sizes) / 1e9:.1f} GB")


def fp8():
    import torch
    import transformers
    import triton
    from loop_trainer.fp8 import FrozenFP8GroupedMoEFn, HAS_TRITON, to_e4m3fnuz

    print(torch.__version__, torch.version.hip, transformers.__version__, triton.__version__)
    assert torch.__version__.split("+")[0] == "2.9.1"
    assert torch.version.hip.startswith("7.2.") and torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    print(device)
    assert "gfx942" in device.gcnArchName and device.total_memory >= 185 * 2**30
    sample = torch.full((2, 96), 0.003, device="cuda", dtype=torch.bfloat16)
    default = torch.nn.functional.rms_norm(sample, (96,))
    fp32_eps = torch.nn.functional.rms_norm(sample, (96,), eps=torch.finfo(torch.float32).eps)
    torch.testing.assert_close(default, fp32_eps, atol=0, rtol=0)

    assert HAS_TRITON
    torch.manual_seed(4)
    indices = torch.stack((torch.arange(128) % 4, (torch.arange(128) + 1) % 4), dim=1)
    gate, gs = to_e4m3fnuz(torch.randn(4, 256, 128).to(torch.float8_e4m3fn),
                           torch.full((4, 2, 1), 0.1))
    down, ds = to_e4m3fnuz(torch.randn(4, 128, 128).to(torch.float8_e4m3fn),
                           torch.full((4, 1, 1), 0.1))
    source = torch.randn(128, 128)
    routing = torch.rand(128, 2)

    def probe(device, dtype):
        x = source.to(device=device, dtype=dtype).requires_grad_()
        w = routing.to(device).requires_grad_()
        y = FrozenFP8GroupedMoEFn.apply(x, w, *(t.to(device) for t in (indices, gate, gs, down, ds)), 10.0)
        dx, dw = torch.autograd.grad(y.float().square().mean(), (x, w))
        return tuple(t.detach().float().cpu() for t in (y, dx, dw))

    for dtype, atol, rtol in ((torch.float32, 8e-4, 5e-3), (torch.bfloat16, 2e-2, 3e-2)):
        torch.testing.assert_close(probe("cuda", dtype), probe("cpu", dtype), atol=atol, rtol=rtol)
    print("GPU FP8 forward and gradients agree with CPU")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "weights":
        weights(Path(sys.argv[2]))
    elif action == "checkpoint":
        import torch

        print(torch.load(sys.argv[2], weights_only=True, map_location="cpu")["step"])
    elif action == "fp8":
        fp8()
    else:
        sys.exit(2)
