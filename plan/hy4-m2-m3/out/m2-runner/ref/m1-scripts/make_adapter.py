"""Synthetic Hy4 adapters in the trainer's contract format (plugin.md (c)): production widths
(3072x4 stream, core 11-20, coda 21-28), built on the meta device (no base weights), then
filled with seeded random values (random.safetensors) or zeros with unit norms (zero.safetensors)."""
import sys, json, hashlib
from pathlib import Path
import torch
from loop_trainer.hy4 import Hy4Backend
from loop_trainer.hy4_config import Hy4Config
from loop_trainer.config import LoopConfig
from loop_trainer.runner import LoopRunner
from loop_trainer.artifacts import write_adapter, read_adapter

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
with torch.device("meta"):
    model = LoopRunner(Hy4Backend(Hy4Config(), init_weights=False), LoopConfig(11, 21, coda_lora_layers=8))
shapes = {k: tuple(v.shape) for k, v in model.adapter_tensors().items()}
cfg = model.export_config({"repo": "synthetic/m1-runner", "revision": "seed-1234"})
g = torch.Generator().manual_seed(1234)
rand = {k: torch.randn(s, generator=g) * 0.02 for k, s in shapes.items()}
zero = {k: (torch.ones(s) if k.endswith("norm.weight") or ".norm_" in k else torch.zeros(s)) for k, s in shapes.items()}
summary = {"tensors": len(shapes), "params": sum(torch.Size(s).numel() for s in shapes.values()), "loop_config": cfg}
for name, payload in (("random", rand), ("zero", zero)):
    p = out / f"{name}.safetensors"
    write_adapter(p, payload, cfg)
    back, meta = read_adapter(p)
    assert meta == cfg and set(back) == set(payload)
    assert all(torch.equal(back[k], payload[k]) for k in payload)
    summary[name] = {"path": str(p), "bytes": p.stat().st_size,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
json.dump(summary, sys.stdout, indent=1, default=str)
