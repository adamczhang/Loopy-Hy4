"""Map every Hy4Backend state_dict name the loader reads to the real FP8 index (meta only)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, sys.argv[2])
from loop_trainer.hy4_config import Hy4Config
from loop_trainer.hy4 import Hy4Backend
from loop_trainer.hy4_weights import _SOURCE_NAMES, _TABLE
root = Path(sys.argv[1])
cfg = Hy4Config.from_local(root)
wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
with torch.device("meta"):
    b = Hy4Backend(cfg, init_weights=False)
missing, used = [], set()
def check(mod, prefix, skip=()):
    for name in mod.state_dict():
        if name in skip: continue
        key = prefix + _SOURCE_NAMES.get(name, name)
        (used.add(key) if key in wm else missing.append(key))
for i, layer in enumerate(b.layers):
    check(layer, f"model.layers.{i}.", {"engram_layer." + n for n in (_TABLE, "lookup_table")})
for m, p in ((b.embed_tokens, "model.embed_tokens."), (b.hc_head, "model.hc_head."), (b.norm, "model.norm."), (b.lm_head, "lm_head.")):
    check(m, p)
unused = sorted(k for k in wm if k not in used and not k.endswith("_scale_inv") and not k.startswith(("vit.", "mtp", "model.mtp")))
print("missing", len(missing), missing[:10])
print("unused text keys", len(unused), sorted({k.split(".", 3)[-1] for k in unused})[:40])
print("cfg", cfg.layer_types.count("indexed_attention"), cfg.engram_layer_ids, cfg.rope_parameters)
