"""Fixed-set curve: mean per-token CE on every SFT (CE-masked) row of the shard, for each checkpoint, at T=2/3
(plus the frozen base at T=1). One runner; adapter tensors are copied in per checkpoint.
Usage: python eval_ce.py CONFIG DATA_DIR CKPT...   (use 'init' for the zero-step adapter)"""
import json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from loop_trainer.cli import _load_backend, _training_data
from loop_trainer.config import LoopConfig
from loop_trainer.objective import LossConfig
from loop_trainer.runner import LoopRunner

cfg = json.loads(Path(sys.argv[1]).read_text())
loop, loss = LoopConfig(**cfg["loop"]), LossConfig(**cfg["loss"])
torch.manual_seed(cfg["seed"])
model = LoopRunner(_load_backend(cfg, loop, "online"), loop).eval()
init = {k: v.detach().clone() for k, v in model.adapter_tensors().items()}
rows = [r for r in _training_data(Path(sys.argv[2]), cfg, loss).rows(vocab_size=model.backend.vocab_size) if any(r.loss_mask)]

def ce(passes):
    total, count = 0.0, 0
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor([r.ids], device=cfg["device"])
            h = model.hidden_states(ids, passes=passes)[0][0, :-1]
            mask = torch.tensor(r.loss_mask[1:], device=ids.device, dtype=torch.bool)
            logits = model.backend.head(h[mask]).float()
            total += float(F.cross_entropy(logits, ids[0, 1:][mask], reduction="sum")); count += int(mask.sum())
    return total / count

print(json.dumps({"sft_rows": len(rows), "base_T1_ce": round(ce(1), 5)}), flush=True)
for name in sys.argv[3:]:
    src = init if name == "init" else torch.load(name, weights_only=True, map_location="cpu")["adapter"]
    with torch.no_grad():
        for k, v in model.adapter_tensors().items():
            v.copy_(src[k])
    print(json.dumps({"ckpt": Path(name).name, "T2_ce": round(ce(2), 5), "T3_ce": round(ce(3), 5)}), flush=True)
