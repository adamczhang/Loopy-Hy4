import sys, re
import torch
sys.path.insert(0, sys.argv[1])
from loop_trainer.hy4_config import Hy4Config
from loop_trainer.hy4 import Hy4Backend
from loop_trainer.config import LoopConfig
from loop_trainer.runner import LoopRunner
with torch.device("meta"):
    m = LoopRunner(Hy4Backend(Hy4Config(), init_weights=False), LoopConfig(11, 21, coda_lora_layers=8))
pat = {}
for k, v in m.adapter_tensors().items():
    p = re.sub(r"^(core_steps|coda)\.\d+", r"\1.N", k)
    pat.setdefault(p, set()).add(tuple(v.shape))
for p in sorted(pat): print(p, sorted(pat[p]))
print(m.export_config({"repo": "x", "revision": "y"}))
