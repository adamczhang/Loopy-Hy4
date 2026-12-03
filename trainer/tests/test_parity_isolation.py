"""CPU checks of the parity harness's isolation tools: the f32 rerun, the isolated MLP, the
trainer's own BF16-vs-f32 floor and the opt-in proposed limits (out/parity-review/DIAG.md "Fix")."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from loop_trainer.rad_weights import RadExperts
from test_model_adapters import IDS, _hy4

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "m350_parity.py"
_spec = importlib.util.spec_from_file_location("m350_parity_iso", _TOOL)
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


def _bf16_hy4():
    """The tiny Hy4 with the dtypes the m350 loader gives: BF16 weights, f32 hyper-connections and router."""
    torch.manual_seed(7)
    model = _hy4().eval().to(torch.bfloat16)
    for layer in model.layers:
        for module in (layer.attn_hc, layer.ffn_hc, getattr(layer.mlp, "gate", None)):
            if module is not None:
                module.float()
    return model


def test_proposed_limit():
    assert parity._proposed_limit(2 ** -7, 0.0, 0.0) == 2 ** -7
    assert parity._proposed_limit(2 ** -7, 0.01, 0.002) == 0.02
    assert parity._proposed_limit(2 ** -7, 0.001, 0.012) == 0.024


def test_float32_upcasts_in_place_and_restores_exactly():
    model = _bf16_hy4()
    for layer in model.layers:
        before = {name: (t.dtype, t.data_ptr(), t.clone()) for name, t in layer.state_dict(keep_vars=True).items()}
        with torch.inference_mode(), parity._float32(layer, torch.bfloat16):
            inside = layer.state_dict(keep_vars=True)
            for name, tensor in inside.items():
                if tensor.is_floating_point() and "embedding" not in name:
                    assert tensor.dtype == torch.float32, name
                    assert torch.equal(tensor, before[name][2].float()), name
        for name, tensor in layer.state_dict(keep_vars=True).items():
            dtype, ptr, value = before[name]
            assert tensor.dtype == dtype and tensor.data_ptr() == ptr and torch.equal(tensor, value), name


@torch.inference_mode()
def test_trainer_floor_on_the_same_input_is_small_and_nonzero():
    model = _bf16_hy4()
    hidden, ctx = model.embed(IDS, None)
    ctx32 = parity._context_float32(ctx)
    assert all(mask.dtype == torch.float32 for mask in ctx32.masks.values())
    for i, layer in enumerate(model.layers):
        routed = model.config.mlp_layer_types[i] == "sparse"
        out, saved = parity._run_layer(model, i, hidden, ctx, True, routed)
        with parity._float32(layer, torch.bfloat16):
            out32, saved32 = parity._run_layer(model, i, hidden.float(), ctx32, True, False)
            iso32 = parity._isolated_mlp(layer, saved["ffn_in"].float())
        assert out.dtype == torch.bfloat16 and out32.dtype == torch.float32
        assert set(saved) >= {"mid", "ffn_in", "mlp_out"} and ("router" in saved) == routed
        for actual, expected in ((out, out32), (saved["ffn_in"], saved32["ffn_in"]),
                                 (saved["mlp_out"], saved32["mlp_out"])):
            assert 0 < parity._error(actual, expected) < 0.05
        # Fed the BF16 run's own ffn_in, the isolated MLP reproduces its mlp_out.
        assert parity._error(parity._isolated_mlp(layer, saved["ffn_in"]), saved["mlp_out"]) == 0
        assert parity._error(iso32, saved["mlp_out"]) < 0.05
        assert layer.post_attention_layernorm.weight.dtype == torch.bfloat16
        hidden = out


def test_float32_keeps_routed_experts_in_their_dtype():
    entries = {}

    def entry(name, shape):
        entries[name] = SimpleNamespace(name=name, shape=shape)
        return entries[name]

    provider = SimpleNamespace(rad=None, _device_experts=None, entry=entry)
    template = SimpleNamespace(num_experts=2, swiglu_limit=7.0, gate_up_proj=torch.empty(2, 8, 4, device="meta"),
                               down_proj=torch.empty(2, 4, 4, device="meta"))
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = RadExperts(provider, "blk.1.", template)
    layer.mlp.proj = nn.Linear(4, 4).to(torch.bfloat16)
    seen = []

    def stub(x, indices, weights):
        seen.append(x.dtype)
        return x * 2

    layer.mlp.experts.forward = stub
    x = torch.randn(3, 4)
    with parity._float32(layer, torch.bfloat16):
        out = layer.mlp.experts(x, None, None)
        assert layer.mlp.proj.weight.dtype == torch.float32
    assert seen == [torch.bfloat16] and out.dtype == torch.float32
    assert layer.mlp.experts.forward is stub and layer.mlp.proj.weight.dtype == torch.bfloat16
    del layer.mlp.experts.forward
    with parity._float32(layer, torch.bfloat16):
        pass
    assert "forward" not in layer.mlp.experts.__dict__


def test_table_lists_isolated_and_chained_taps():
    row = {"layer": 0, "mlp": "dense", "residual": 0.014, "residual_limit": 2 ** -7, "residual_engine_floor": 0.0,
           "ffn_in": 0.0104, "ffn_in_limit": 2 ** -7, "ffn_in_engine_floor": 0.0,
           "mlp_out": 0.0303, "mlp_out_limit": 2 ** -7, "mlp_out_engine_floor": 0.0, "isolated_mlp_out": 0.006,
           "f32": {"residual_rel_l2": 0.013, "ffn_in": 0.01, "mlp_out": 0.03, "isolated_mlp_out": 0.004},
           "trainer_floor": {"resid": 0.003, "ffn_in": 0.002, "mlp_out": 0.006, "isolated_mlp_out": 0.005},
           "proposed": {"residual": 2 ** -7, "ffn_in": 2 ** -7, "mlp_out": 0.012}}
    text = parity._table_markdown([row], 2 ** -7)
    lines = [line for line in text.splitlines() if line.startswith("| 0 ")]
    assert len(lines) == 4
    assert lines[0].split(" | ")[2:4] == ["isolated mlp_out", "0.0060"]
    assert lines[-1].endswith("| 0.0078 | 0.0120 |")


@pytest.mark.parametrize("flags", [
    {"layerwise": True, "chained": True},
    {"layerwise": False, "isolate_mlp": True},
    {"layerwise": False, "chained": True, "trainer_floor": True},
    {"layerwise": True, "proposed_limits": True},
    {"layerwise": False, "chained": True, "only_layers": [0]},
])
def test_compare_rejects_inconsistent_flags(tmp_path, flags):
    layerwise = flags.pop("layerwise")
    with pytest.raises(ValueError):
        parity.compare({}, tmp_path, 2 ** -7, 0.1, 0.98, layerwise, **flags)
