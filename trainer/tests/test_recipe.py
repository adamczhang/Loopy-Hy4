from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from loop_trainer.artifacts import restore_checkpoint
from loop_trainer.cli import _think_mask
from loop_trainer.model import Qwen2Backend
from loop_trainer.objective import training_loss
from loop_trainer.optimizer import OptimizerConfig, build_optimizer, cosine_lr_multiplier
from loop_trainer.runner import LoopRunner

from test_trainer import BASE, IDS, LOOP, LOSS, MASK, loop_model, tiny_qwen


def test_thinking_markers_preserve_predictor_alignment():
    row = {"prompt_len": 4, "think": True}
    ids = [120029, 10, 120030, 120029, 2, 3, 120030, 4, 120025]
    assert _think_mask(row, ids, (120029, 120030)) == [
        False, False, False, True, True, True, False, False, False,
    ]
    assert _think_mask({**row, "think": False}, ids, (120029, 120030)) is None
    assert _think_mask(row, ids[:6], (120029, 120030)) is None


def test_stop_and_retention_match_independent_probabilities():
    model = loop_model()
    with torch.no_grad():
        for parameter in model.adapter_tensors().values():
            parameter.add_(torch.randn_like(parameter) * 0.15)
        student = model(IDS)[:, :-1].double().softmax(-1)
        teacher = model(IDS, passes=1)[:, :-1].double().softmax(-1)
    token_kl = (teacher * (teacher.log() - student.log())).sum(-1)
    think = torch.zeros_like(MASK)
    think[0, 2:4] = True
    cfg = replace(LOSS, kl_weight=0.2, stop_weight=0.15)
    scores = training_loss(model, IDS, MASK, cfg, think_mask=think)
    pt = teacher[..., list(cfg.stop_ids)].sum(-1)[think[:, :-1]]
    ps = student[..., list(cfg.stop_ids)].sum(-1)[think[:, :-1]]
    stop = (pt * (pt / ps).log() + (1 - pt) * ((1 - pt) / (1 - ps)).log()).mean()
    weighted_kl = (token_kl * torch.tensor([[0.2], [1.0]])).mean()
    torch.testing.assert_close(scores["stop"].double(), stop, atol=1e-7, rtol=0)
    torch.testing.assert_close(
        (scores["loss"] - scores["ce"] - cfg.stop_weight * scores["stop"]).double(),
        weighted_kl, atol=5e-7, rtol=0,
    )
    assert training_loss(model, IDS, MASK, cfg)["stop"] == 0


def test_optimizer_groups_schedule_and_legacy_resume(tmp_path):
    model = loop_model()
    params = model.adapter_tensors()
    cfg = OptimizerConfig()
    optimizer, gate_params, clipped_projections = build_optimizer(params, cfg)
    gates, mixers, loras = optimizer.param_groups
    assert gates["lr"] == pytest.approx(15e-4)
    assert gates["weight_decay"] == 0
    assert mixers["lr"] == 1e-4
    assert loras["lr"] == 2.5e-5
    assert len(gate_params) + len(clipped_projections) == len(params)
    assert any(p is params["workspace_entry.norm_a.weight"] for p in gate_params)
    assert any(p is params["core_steps.0.layer.self_attn.q_proj.pass_delta"] for p in gate_params)
    assert cosine_lr_multiplier(0, 150, cfg) == pytest.approx(1 / 15)
    assert cosine_lr_multiplier(14, 150, cfg) == 1
    assert cosine_lr_multiplier(15, 150, cfg) == 1
    assert cosine_lr_multiplier(150, 150, cfg) == pytest.approx(0.1)

    legacy = torch.optim.AdamW(params.values(), lr=1e-4)
    training_loss(model, IDS, MASK, LOSS)["loss"].backward()
    legacy.step()
    path = tmp_path / "legacy.pt"
    torch.save({
        "adapter": {k: p.detach() for k, p in params.items()},
        "loop_config": model.export_config(BASE), "step": 1, "optimizer": legacy.state_dict(),
    }, path)
    assert restore_checkpoint(path, model, optimizer, base=BASE) == 1
    for param, expected in legacy.state.items():
        torch.testing.assert_close(optimizer.state[param], expected, atol=0, rtol=0)
    assert gates["weight_decay"] == 0


class BufferedProjection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.in_features = projection.in_features
        self.out_features = projection.out_features
        self.register_buffer("packed", projection.weight.detach().to(torch.float8_e4m3fn))
        self.register_buffer("bias", projection.bias.detach())

    def forward(self, value):
        return F.linear(value, self.packed.to(value.dtype), self.bias.to(value.dtype))


def test_lora_attaches_to_buffer_only_fp8_projection():
    base = tiny_qwen()
    layer = base.model.layers[LOOP.core_start]
    layer.self_attn.q_proj = BufferedProjection(layer.self_attn.q_proj)
    with torch.no_grad():
        stock = base(IDS, use_cache=False).logits
    model = LoopRunner(Qwen2Backend(base), LOOP).train()
    torch.testing.assert_close(model(IDS), stock, atol=1e-6, rtol=0)
    training_loss(model, IDS, MASK, LOSS)["loss"].backward()
    b = model.adapter_tensors()["core_steps.0.layer.self_attn.q_proj.lora_b"]
    assert b.grad.abs().sum() > 0
    assert layer.self_attn.q_proj.base.packed.grad is None
