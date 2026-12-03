"""Reviewer probes for commit 0d07627: independent golden of the SPIKE section 4 math, sdpa path, ckpt grads."""
import copy
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from loop_trainer.config import LoopConfig
from loop_trainer.model import Qwen2Backend
from loop_trainer.objective import LossConfig, training_loss
from loop_trainer.runner import LoopRunner

torch.manual_seed(0)
IDS = torch.tensor([[4, 5, 6, 7, 8, 9, 2, 3, 10, 11]])


def tiny(attn=None):
    torch.manual_seed(42)
    cfg = Qwen2Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=True)
    if attn:
        cfg._attn_implementation = attn
    return Qwen2ForCausalLM(cfg).eval()


def gn(x, w, H, eps=1e-6):
    s = x.float().unflatten(-1, (-1, H))
    rms = (s.square().mean(-1, keepdim=True) + eps).sqrt()
    return (s / rms).flatten(-2) * w, rms


def golden(base, sd, cfg, T):
    """Spec forward: merged-weight copies of the base per pass; entry and mixer from SPIKE section 4."""
    H = base.config.hidden_size
    S = cfg.slots
    ms = T_train = cfg.T
    ms = T_train - 2

    def clamp(i):
        return max(0, min(i, S - 1, ms))

    def merged(layer_idx, prefix, p_idx, r_idx):
        layer = copy.deepcopy(base.model.layers[layer_idx])
        for mod in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            a, b = sd[f"{prefix}.{mod}.lora_a"], sd[f"{prefix}.{mod}.lora_b"]
            gate = torch.ones(a.shape[0])
            if p_idx is not None:
                gate = gate + sd[f"{prefix}.{mod}.pass_delta"][p_idx] + sd[f"{prefix}.{mod}.rem_delta"][r_idx]
            lin = layer.get_submodule(mod)
            with torch.no_grad():
                lin.weight += (b * gate * (cfg.lora_alpha / cfg.lora_rank)) @ a
        return layer

    m = base.model
    h = m.embed_tokens(IDS)
    pos = torch.arange(IDS.shape[1])[None]
    rot = m.rotary_emb(h, pos)
    mask = None if m.config._attn_implementation == "sdpa" else torch.full((IDS.shape[1],) * 2, -1e9).triu(1)[None, None]

    def run(layer, x):
        out = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=rot, use_cache=False)
        return out[0] if isinstance(out, tuple) else out

    for i in range(cfg.core_start):
        h = run(m.layers[i], h)
    anchor = h
    for i in range(cfg.core_start, cfg.core_end):
        h = run(m.layers[i], h)
    mprev = h
    for p in range(1, T):
        pi, ri = clamp(p - 1), clamp(T - 1 - p)
        e = "workspace_entry"
        gs = torch.tanh(sd[f"{e}.g_state_base"] + sd[f"{e}.g_state_pass"][pi] + sd[f"{e}.g_state_rem"][ri])
        gm = sd[f"{e}.g_mix_base"] + sd[f"{e}.g_mix_pass"][pi] + sd[f"{e}.g_mix_rem"][ri]
        ns, _ = gn(mprev, sd[f"{e}.norm_s.weight"], H)
        na, rms_a = gn(anchor, sd[f"{e}.norm_a.weight"], H)
        s_hat = (ns.unflatten(-1, (-1, H)) * rms_a).flatten(-2)
        delta = torch.cat([ns, na], -1) @ sd[f"{e}.entry_a"].T @ sd[f"{e}.entry_b"].T
        x = (anchor.float() + gs * (s_hat - anchor.float()) + gm * delta).to(anchor.dtype)
        for k, li in enumerate(range(cfg.core_start, cfg.core_end)):
            c = f"core_steps.{k}.mixer"
            g = sd[f"{c}.gamma"] + sd[f"{c}.gamma_pass"][pi] + sd[f"{c}.gamma_rem"][ri]
            dk = sd[f"{c}.delta_kappa"] + sd[f"{c}.dkappa_pass"][pi] + sd[f"{c}.dkappa_rem"][ri]
            nm, _ = gn(mprev, sd[f"{c}.norm.weight"], H)
            d = nm @ sd[f"{c}.mix_a"].T @ sd[f"{c}.mix_b"].T
            x = (x.float() + dk * x.float() + g * d).to(x.dtype)
            x = run(merged(li, f"core_steps.{k}.layer", pi, ri), x)
        mprev = x
    h = mprev
    for j, li in enumerate(range(cfg.core_end, len(m.layers))):
        layer = merged(li, f"coda.{j}", None, None) if (T > 1 and j < cfg.coda_lora_layers) else m.layers[li]
        h = run(layer, h)
    return base.lm_head(m.norm(h))


def main():
    results = []
    for attn in ("eager", "sdpa"):
        base = tiny(attn)
        ref_base = copy.deepcopy(base)
        cfg = LoopConfig(core_start=1, core_end=3, T=3, coda_lora_layers=1, entry_rank=8, mixer_rank=6,
                         lora_rank=4, activation_checkpointing=True)
        model = LoopRunner(Qwen2Backend(base), cfg).train()
        torch.manual_seed(1)
        with torch.no_grad():
            for k, p in model.adapter_tensors().items():
                p.add_(torch.randn_like(p) * 0.2)
        sd = {k: v.detach().clone() for k, v in model.adapter_tensors().items()}
        with torch.no_grad():
            for T in (1, 2, 3, 5):
                got = model(IDS, passes=T)
                want = golden(ref_base, sd, cfg, T)
                err = (got - want).abs().max().item()
                results.append((attn, f"golden T={T}", err))
        # gradient equality with and without activation checkpointing
        loss_cfg = LossConfig(stop_ids=(1, 2), head_chunk_size=4)
        mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        grads = []
        for ck in (True, False):
            model.config.__dict__["activation_checkpointing"] = ck  # frozen dataclass; probe only
            model.zero_grad()
            training_loss(model, IDS, mask, loss_cfg)["loss"].backward()
            grads.append({k: p.grad.clone() for k, p in model.adapter_tensors().items()})
        gerr = max((grads[0][k] - grads[1][k]).abs().max().item() for k in grads[0])
        results.append((attn, "grad ckpt vs none", gerr))
        zero = sum(1 for k, g in grads[1].items() if g.abs().sum() == 0)
        results.append((attn, "adapter tensors with all-zero grad (random adapter)", zero))
    for r in results:
        print(*r)


if __name__ == "__main__":
    sys.exit(main())
