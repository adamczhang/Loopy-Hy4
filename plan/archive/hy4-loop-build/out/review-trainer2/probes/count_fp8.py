import sys, collections, math
import torch
sys.path.insert(0, sys.argv[1])
from loop_trainer.hy4_config import Hy4Config
from loop_trainer.hy4 import Hy4Backend
from loop_trainer.config import LoopConfig
from loop_trainer.runner import LoopRunner
from loop_trainer.fp8 import to_e4m3fnuz
for core, coda in ((11, 21), (14, 26)):
    with torch.device("meta"):
        m = LoopRunner(Hy4Backend(Hy4Config(), init_weights=False), LoopConfig(core, coda, coda_lora_layers=8))
    t = m.adapter_tensors(); groups = collections.Counter()
    for k, v in t.items():
        g = "entry" if k.startswith("workspace_entry") else "mixer" if ".mixer." in k else ("core_lora_pass" if k.endswith(("pass_delta", "rem_delta")) else "core_lora") if k.startswith("core_steps") else "coda_lora"
        groups[g] += v.numel()
    print(core, coda, sum(groups.values()), dict(groups), "keys", len(t), "dtypes", {str(v.dtype) for v in t.values()})
# FP8: all 256 OCP codes, independent decode
codes = torch.arange(256, dtype=torch.uint8)
fn = codes.view(torch.float8_e4m3fn).reshape(16, 16)
q, s2 = to_e4m3fnuz(fn, torch.tensor([[0.37]]))
a, b = fn.float() * 0.37, q.float() * s2
nan_ok = torch.equal(a.isnan(), b.isnan()); fin = ~a.isnan()
print("fnuz exact", nan_ok and torch.equal(a[fin], b[fin]), "s2", s2.item(), "negzero->", q.view(torch.uint8).flatten()[0x80].item(),
      "max", b[fin].abs().max().item(), "fnuz max", torch.finfo(torch.float8_e4m3fnuz).max)
