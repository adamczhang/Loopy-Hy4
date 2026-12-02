"""Nonzero loop reference adapted from the Stage 1 review probe."""

import copy
from dataclasses import replace

import pytest
import torch

from loop_trainer.model import Qwen2Backend
from loop_trainer.objective import training_loss
from loop_trainer.runner import LoopRunner

from test_trainer import IDS, LOOP, LOSS, MASK, tiny_qwen


def gn(x, w, H, eps=1e-6):
    s = x.float().unflatten(-1, (-1, H))
    rms = (s.square().mean(-1, keepdim=True) + eps).sqrt()
    return (s / rms).flatten(-2) * w, rms


def golden(base, sd, cfg, passes):
    """Spec forward: merged-weight copies of the base per pass; entry and mixer from SPIKE section 4."""
    H = base.config.hidden_size
    S = cfg.slots
    trained_cap = max(cfg.train_passes or (cfg.T,)) - 2

    def clamp(i):
        return max(0, min(i, S - 1, trained_cap))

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
        return out

    for i in range(cfg.core_start):
        h = run(m.layers[i], h)
    anchor = h
    for i in range(cfg.core_start, cfg.core_end):
        h = run(m.layers[i], h)
    mprev = h
    for p in range(1, passes):
        pi, ri = clamp(p - 1), clamp(passes - 1 - p)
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
        layer = merged(li, f"coda.{j}", None, None) if (passes > 1 and j < cfg.coda_lora_layers) else m.layers[li]
        h = run(layer, h)
    return base.lm_head(m.norm(h))


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_nonzero_loop_matches_merged_weight_reference(attention):
    base = tiny_qwen(attention)
    reference = copy.deepcopy(base)
    cfg = replace(LOOP, T=2, train_passes=(2, 3))
    model = LoopRunner(Qwen2Backend(base), cfg).train()
    torch.manual_seed(1)
    with torch.no_grad():
        params = model.adapter_tensors()
        for param in params.values():
            param.add_(0.2 * torch.randn_like(param))
        for passes in (1, 2, 3, 5):
            torch.testing.assert_close(
                model(IDS, passes=passes), golden(reference, params, cfg, passes), atol=5e-5, rtol=2e-5,
            )

    gradients = []
    for checkpointing in (True, False):
        model.config = replace(cfg, activation_checkpointing=checkpointing)
        model.zero_grad(set_to_none=True)
        training_loss(model, IDS, MASK, LOSS, passes=3)["loss"].backward()
        gradients.append({name: p.grad.clone() for name, p in params.items()})
    assert all(grad.isfinite().all() and grad.abs().sum() > 0 for grad in gradients[0].values())
    torch.testing.assert_close(*gradients, atol=0, rtol=0)
