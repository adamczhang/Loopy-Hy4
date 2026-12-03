"""Desk check (CPU): does keptn's int8 activation path in the dense MLP explain layer 0's isolated error?
Emulates had_quant_act_i8g (128-wide Hadamard, per-group amax/127, RNE) on the gate_up and down inputs of
the trainer's f32 layer-0 MLP and compares with the engine's mlp_out tap. Usage: python emu.py CFG CAPTURE"""
import importlib.util, json, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from loop_trainer.cli import _base_identity, _execution
from loop_trainer.hy4_rad import _build_backend, _load_layer, open_hy4_rad_weights

tool = Path(__file__).resolve().parents[0]
spec = importlib.util.spec_from_file_location("p", sys.argv[3])
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2])
device, dtype = _execution(cfg)
plan = json.loads((out / "plan.json").read_text())
cap = p.Capture(out, device, plan["max_rows"])
ident = _base_identity(cfg)
prov = open_hy4_rad_weights(Path(cfg["rad_path"]), device=device, dtype=dtype, expected_sha256=ident["sha256"],
                            revision=ident["revision"], expert_decode="cpu")
backend = _build_backend(prov, 11, "parity")
layer = backend.layers[0]
_load_layer(prov, layer, "blk.0.")
size = backend.hidden_size
H = torch.ones(1, 1)
while H.shape[0] < 128:
    H = torch.cat((torch.cat((H, H), 1), torch.cat((H, -H), 1)), 0)
H = H / 128 ** 0.5

def q8(x):
    g = (x.reshape(*x.shape[:-1], -1, 128) @ H.T)
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    g = torch.round(g / s).clamp(-127, 127) * s
    return (g @ H).reshape(x.shape)

with torch.inference_mode():
    x = cap.tap("ffn_in_norm.0", size).float()
    ref = cap.tap("mlp_out.0", size).float()
    mlp, norm = layer.mlp, layer.post_mlp_layernorm
    W = {k: getattr(mlp, k).weight.float() for k in ("gate_proj", "up_proj", "down_proj")}
    nw = norm.weight.float()
    def run(qin, qmid, bf16_mid=False):
        a = q8(x) if qin else x
        prod = F.silu(F.linear(a, W["gate_proj"])) * F.linear(a, W["up_proj"])
        if bf16_mid:
            prod = prod.bfloat16().float()
        prod = q8(prod) if qmid else prod
        y = F.linear(prod, W["down_proj"])
        return F.rms_norm(y, (size,), nw, norm.variance_epsilon)
    clean = run(False, False)
    rows = {}
    for name, args in {"f32 clean": (False, False), "int8 gate_up input": (True, False),
                       "int8 down input": (False, True), "int8 both (engine-like)": (True, True),
                       "int8 both, bf16 product": (True, True, True)}.items():
        y = run(*args)
        rows[name] = {"vs_engine": p._error(y, ref), "vs_f32_clean": p._error(y, clean)}
    # per-row error profile of the clean f32 MLP against the engine
    per_row = ((clean - ref).norm(dim=-1) / ref.norm(dim=-1)).sort(descending=True).values
    rows["clean_per_row"] = {"max": float(per_row[0]), "median": float(per_row[len(per_row) // 2]),
                             "top5_share_sq": float((per_row[:5] ** 2).sum() / (per_row ** 2).sum())}
    print(json.dumps(rows, indent=1))
