"""m3-smoke: export round trip. Load the training checkpoint's adapter into runner A, the exported
safetensors (via load_adapter) into a fresh runner B; compare every tensor bitwise and the logits
of one data row at T=2 and T=3. Also compares A against a zero-init runner (the adapter actually moved).

Usage: python roundtrip.py CONFIG CHECKPOINT EXPORTED.safetensors DATA_DIR
"""
import json
import sys
from pathlib import Path

import torch

from loop_trainer.artifacts import load_adapter
from loop_trainer.cli import _base_identity, _load_backend, _training_data
from loop_trainer.config import LoopConfig
from loop_trainer.objective import LossConfig
from loop_trainer.runner import LoopRunner

cfg_path, ckpt, exported, data_dir = map(Path, sys.argv[1:5])
cfg = json.loads(cfg_path.read_text())
loop, loss = LoopConfig(**cfg["loop"]), LossConfig(**cfg["loss"])
base = _base_identity(cfg)
torch.manual_seed(cfg["seed"])
# One backend per runner: LoopRunner swaps its LoRA modules into the backend's layers.
fresh = LoopRunner(_load_backend(cfg, loop, "online"), loop).eval()
fresh_tensors = {k: v.detach().clone() for k, v in fresh.adapter_tensors().items()}
a = LoopRunner(_load_backend(cfg, loop, "online"), loop).eval()
b = LoopRunner(_load_backend(cfg, loop, "online"), loop).eval()
backend = fresh.backend
state = torch.load(ckpt, weights_only=True, map_location="cpu")
with torch.no_grad():
    for key, value in a.adapter_tensors().items():
        value.copy_(state["adapter"][key])
load_adapter(exported, b, base=base)
ta, tb = a.adapter_tensors(), b.adapter_tensors()
mismatched = [k for k in ta if not torch.equal(ta[k].float().cpu(), tb[k].float().cpu())]
moved = sum(not torch.equal(ta[k].float().cpu(), fresh_tensors[k].float().cpu()) for k in ta)
row = next(_training_data(data_dir, cfg, loss).rows(vocab_size=backend.vocab_size))
ids = torch.tensor([row.ids], device=cfg["device"])
out = {"tensors": len(ta), "tensor_mismatches": len(mismatched), "tensors_changed_from_init": moved,
       "ckpt_step": state["step"]}
with torch.no_grad():
    for passes in (2, 3):
        la = a.backend.head(a.hidden_states(ids, passes=passes)[0])
        lb = b.backend.head(b.hidden_states(ids, passes=passes)[0])
        lf = backend.head(fresh.hidden_states(ids, passes=passes)[0])
        lt = backend.head(fresh.hidden_states(ids, passes=1)[0])
        out[f"T{passes}_logits_identical"] = bool(torch.equal(la, lb))
        out[f"T{passes}_trained_vs_init_maxabs"] = float((la.float() - lf.float()).abs().max())
        out[f"T{passes}_init_vs_T1_maxabs"] = float((lf.float() - lt.float()).abs().max())
print(json.dumps(out))
