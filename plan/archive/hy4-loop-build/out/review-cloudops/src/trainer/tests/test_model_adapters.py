import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

from loop_trainer.artifacts import load_adapter, read_adapter, write_adapter
from loop_trainer.cli import main
from loop_trainer.config import LoopConfig
from loop_trainer.fp8 import FrozenFP8GroupedMoEFn, dequant_fp8_block_single, to_e4m3fnuz
from loop_trainer.hy4 import Hy4Backend
from loop_trainer.hy4_config import Hy4Config
from loop_trainer.hy4_reference import check_pr_parity
from loop_trainer.hy4_weights import _SOURCE_NAMES, load_hy4
from loop_trainer.model import Qwen2Backend
from loop_trainer.moonlight import MoonlightBackend
from loop_trainer.objective import LossConfig, training_loss
from loop_trainer.runner import LoopRunner
from test_trainer import tiny_qwen

IDS = torch.tensor([[4, 5, 6, 7, 8, 9, 2]])
MASK = torch.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=torch.bool)
LOOP = LoopConfig(1, 3, T=3, coda_lora_layers=1, lora_rank=4, entry_rank=8, mixer_rank=6, activation_checkpointing=True)
LOSS = LossConfig(stop_ids=(2,), head_chunk_size=4)
BASE = {"repo": "tiny", "revision": "seed-42"}


def _hy4():
    return Hy4Backend(Hy4Config(
        hidden_size=32, vocab_size=48, num_hidden_layers=4, num_attention_heads=2, swa_num_attention_heads=3,
        layer_types=["indexed_attention", "sliding_attention", "indexed_attention", "sliding_attention"],
        q_lora_rank=12, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=8, v_head_dim=4,
        intermediate_size=64, routed_expert_hidden_size=16, moe_intermediate_size=16,
        n_routed_experts=4, num_experts_per_tok=2, sliding_window=4, index_topk=32,
        pad_token_id=0, engram_pad_id=0, engram_layer_ids=[1, 2, 4],
        engram_layer_head_vocab_sizes={str(i): [[7, 11], [13, 17]] for i in (1, 2, 4)},
        engram_lookup_table_size=48, engram_n_head_per_ngram=2, engram_n_embed_per_ngram=8,
        rope_parameters={name: {"mrope_section": [2, 1, 1]}
                         for name in ("indexed_attention", "sliding_attention")},
    ))


def _moonlight():
    return DeepseekV3ForCausalLM(DeepseekV3Config(
        hidden_size=32, vocab_size=48, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
        intermediate_size=64, moe_intermediate_size=16, n_routed_experts=4, n_shared_experts=2,
        num_experts_per_tok=2, n_group=1, topk_group=1, first_k_dense_replace=1, kv_lora_rank=8,
        q_lora_rank=None, qk_nope_head_dim=4, qk_rope_head_dim=8, v_head_dim=4,
    )).eval()


def _stock_hy4(model, ids):
    hidden, context = model.embed(ids, None)
    for index in range(len(model.layers)):
        hidden = model.run_layer(index, hidden, context, pass_index=0)
    return model.head(hidden)


def _tiny_model(arch):
    torch.manual_seed(42)
    if arch == "hy4":
        backend = _hy4().eval()
        stock = _stock_hy4(backend, IDS)
    else:
        base = _moonlight()
        stock = base(IDS, use_cache=False).logits
        backend = MoonlightBackend(base)
    return LoopRunner(backend, LOOP).train(), stock.detach()


@pytest.mark.parametrize("arch", ["moonlight", "hy4"])
def test_mla_moe_loop_training_and_export(arch, tmp_path):
    model, stock = _tiny_model(arch)
    with torch.no_grad():
        for passes in (1, 2, 3):
            torch.testing.assert_close(model(IDS, passes=passes), stock, atol=1e-6, rtol=0)
    adapter = model.adapter_tensors()
    optimizer = torch.optim.AdamW(adapter.values(), lr=0.03)
    before = training_loss(model, IDS, MASK, LOSS)["loss"]
    before.backward()
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all()
        else:
            assert param.grad is None
    assert {id(p) for p in adapter.values()} == {id(p) for p in model.parameters() if p.requires_grad}
    assert adapter["core_steps.0.layer.mlp.gate.lora_b"].grad.abs().sum() > 0

    optimizer.step()
    for _ in range(4):
        optimizer.zero_grad()
        training_loss(model, IDS, MASK, LOSS)["loss"].backward()
        optimizer.step()
    with torch.no_grad():
        assert training_loss(model, IDS, MASK, LOSS)["loss"] < before - 0.02
        torch.testing.assert_close(model(IDS, passes=1), stock, atol=1e-6, rtol=0)

    path = tmp_path / "adapter.safetensors"
    write_adapter(path, adapter, model.export_config(BASE))
    saved, metadata = read_adapter(path)
    assert set(saved) == set(adapter)
    assert all(tensor.dtype == torch.float32 for tensor in saved.values())
    assert metadata["hc_mult"] == (4 if arch == "hy4" else 1)
    assert "core_steps.0.layer.mlp.gate.lora_a" in saved
    assert "core_steps.0.layer.mlp.gate.projection.lora_a" not in saved
    if arch == "hy4":
        assert "core_steps.0.layer.self_attn.linear_gate.lora_a" in saved
        assert "core_steps.0.layer.self_attn.kv_b_proj.lora_a" not in saved
    restored, _ = _tiny_model(arch)
    load_adapter(path, restored, base=BASE)
    torch.testing.assert_close(adapter, restored.adapter_tensors(), atol=0, rtol=0)
    torch.testing.assert_close(model(IDS), restored(IDS), atol=0, rtol=0)


def test_hy4_production_export_shapes(tmp_path):
    with torch.device("meta"):
        base = Hy4Backend(Hy4Config(), init_weights=False)
        model = LoopRunner(base, LoopConfig(11, 21, coda_lora_layers=8))
    adapters = model.adapter_tensors()
    width = 3072 * 4
    assert adapters["workspace_entry.entry_a"].shape == (128, 2 * width)
    assert adapters["workspace_entry.entry_b"].shape == (width, 128)
    assert adapters["workspace_entry.norm_s.weight"].shape == (width,)
    assert adapters["workspace_entry.g_state_pass"].shape == (7, width)
    for i in range(10):
        assert adapters[f"core_steps.{i}.mixer.mix_a"].shape == (128, width)
        assert adapters[f"core_steps.{i}.mixer.gamma_rem"].shape == (7, width)
    assert adapters["core_steps.0.layer.self_attn.q_a_proj.lora_b"].shape == (1024, 16)
    assert adapters["core_steps.0.layer.self_attn.q_b_proj.lora_b"].shape == (16384, 16)
    assert adapters["core_steps.2.layer.self_attn.q_b_proj.lora_b"].shape == (8192, 16)
    assert adapters["core_steps.0.layer.mlp.routed_expert_down_proj.lora_b"].shape == (1536, 16)
    assert adapters["coda.7.mlp.routed_expert_up_proj.lora_b"].shape == (3072, 16)
    assert adapters["core_steps.0.layer.mlp.gate.lora_b"].shape == (512, 16)
    config = model.export_config(BASE)
    assert config["engram_rule"] == "anchor"
    assert (config["hidden_size"], config["hc_mult"]) == (3072, 4)
    payload = {key: torch.zeros(value.shape) for key, value in adapters.items()}
    payload["workspace_entry.norm_s.weight"].fill_(1)
    path = tmp_path / "full-width.safetensors"
    write_adapter(path, payload, config)
    loaded, metadata = read_adapter(path)
    assert metadata == config
    torch.testing.assert_close(loaded, payload, atol=0, rtol=0)


def _save_tiny_hy4(root: Path):
    torch.manual_seed(42)
    backend = _hy4()
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "text_config": asdict(backend.config)}))
    components = {
        "model.embed_tokens.": backend.embed_tokens, "model.hc_head.": backend.hc_head,
        "model.norm.": backend.norm, "lm_head.": backend.lm_head,
    }
    components.update({f"model.layers.{i}.": layer for i, layer in enumerate(backend.layers)})
    index = {}
    for i, (prefix, module) in enumerate(components.items()):
        tensors = {}
        for name, tensor in module.state_dict().items():
            key = prefix + _SOURCE_NAMES.get(name, name)
            if ".experts." in key or key.endswith("self_attn.q_b_proj.weight"):
                scale = 0.00025
                tensors[key] = (tensor / scale).to(torch.float8_e4m3fn)
                tensors[key + "_scale_inv"] = torch.full((*tensor.shape[:-2], 1, 1), scale)
            elif key.endswith("multi_head_embedding.embedding.weight"):
                tensors[key] = tensor.bfloat16()
            else:
                tensors[key] = tensor
        filename = f"model-{i}.safetensors"
        save_file(tensors, root / filename)
        index.update(dict.fromkeys(tensors, filename))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hy4_sharded_load_cached_train_and_export(tmp_path, dtype, make_manifest):
    weights = tmp_path / "weights"
    _save_tiny_hy4(weights)
    args = dict(device=torch.device("cpu"), dtype=dtype, core_start=LOOP.core_start)
    ocp = load_hy4(weights, phase="online", **args)
    fnuz = load_hy4(weights, phase="online", **args, fp8_fnuz=True)
    memory = fnuz.layers[1].engram_layer.multi_head_embedding
    mapped, bf16 = memory.mapped_weight
    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable and bf16
    assert memory.embedding.weight.is_meta
    table = load_file(weights / "model-5.safetensors")["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"]
    selected = torch.tensor([[[1, 2, 3, 4]]])
    torch.testing.assert_close(memory(selected), table[selected + memory.offsets], rtol=0, atol=0)
    with torch.no_grad():
        expected = _stock_hy4(ocp, IDS)
        torch.testing.assert_close(_stock_hy4(fnuz, IDS), expected, atol=0, rtol=0)

    config = tmp_path / "train.json"
    config.write_text(json.dumps({
        "arch": "hyv4flash", "model_path": str(weights), "device": "cpu", "dtype": str(dtype).removeprefix("torch."),
        "base": BASE, "loop": asdict(LOOP), "loss": asdict(LOSS), "seed": 42,
        "seq_len": 32, "learning_rate": 0.03, "fp8_fnuz": True,
    }))
    data = make_manifest(weights, [{
        "ids": IDS[0].tolist(), "loss_mask": MASK[0].int().tolist(), "length": 7,
        "prompt_len": 3, "teacher_span": [3, 7],
    }]).parent
    cache = tmp_path / "cache"
    common = ["--config", str(config), "--data", str(data), "--cache-dir", str(cache)]
    main(["check-hy4-reference", "--config", str(config), "--data", str(data)])
    main(["cache", *common])
    cached, = cache.glob("*.safetensors")
    anchors = load_file(cached)
    assert set(anchors) == {"anchor", "engram.3"}
    with torch.no_grad():
        anchor, context = fnuz.prelude(IDS, None, LOOP.core_start)
        torch.testing.assert_close(anchors["anchor"], anchor, atol=0, rtol=0)
        torch.testing.assert_close(anchors["engram.3"], context.lookups[3], atol=0, rtol=0)
        resident = load_hy4(weights, phase="train", **args, fp8_fnuz=True)
        assert resident.embed_tokens.weight.is_meta
        runner = LoopRunner(resident, LOOP)
        hidden, _ = runner.hidden_from_anchor(
            *resident.resume_prelude(IDS, anchor, context.lookups, LOOP.core_start), passes=1,
        )
        torch.testing.assert_close(resident.head(hidden), expected, atol=0, rtol=0)
    checkpoint = tmp_path / "train.pt"
    main(["train", *common, "--steps", "2", "--checkpoint-every", "1", "--checkpoint", str(checkpoint)])
    assert checkpoint.with_stem("train-step-1").exists()
    output = tmp_path / "ckpt_final.safetensors"
    main(["export", "--checkpoint", str(checkpoint), "--output", str(output)])
    load_adapter(output, runner, base=BASE)


def test_fp8_fnuz_exact_decoding_of_all_ocp_codes():
    codes = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    weights = codes.view(torch.float8_e4m3fn)
    scales = torch.tensor([[0.03125]])
    fnuz, doubled = to_e4m3fnuz(weights, scales)
    assert fnuz.dtype == torch.float8_e4m3fnuz
    assert doubled.item() == 2 * scales.item()
    torch.testing.assert_close(
        dequant_fp8_block_single(fnuz, doubled, torch.float32),
        dequant_fp8_block_single(weights, scales, torch.float32),
        rtol=0, atol=0, equal_nan=True,
    )
    assert fnuz.view(torch.uint8)[8, 0] == 0


def test_frozen_fp8_grouped_backward_matches_autograd():
    torch.manual_seed(42)
    x = torch.randn(5, 4, requires_grad=True)
    routing = torch.randn(5, 2, requires_grad=True)
    indices = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1], [0, 2]])
    gu, down = [torch.randn(*shape).to(torch.float8_e4m3fn) for shape in ((3, 12, 4), (3, 4, 6))]
    scales = torch.ones(3, 1, 1)
    limit = 0.7
    actual = FrozenFP8GroupedMoEFn.apply(x, routing, indices, gu, scales, down, scales, limit)
    expanded = x[:, None, :, None].expand(-1, 2, -1, -1)
    gate, up = (gu.float()[indices] @ expanded).squeeze(-1).chunk(2, dim=-1)
    acted = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
    weighted = (down.float()[indices] @ acted.unsqueeze(-1)).squeeze(-1) * routing.unsqueeze(-1)
    expected = weighted.sum(dim=1)
    torch.testing.assert_close(actual, expected)
    for left, right in zip(
        torch.autograd.grad(actual.square().sum(), (x, routing)),
        torch.autograd.grad(expected.square().sum(), (x, routing)),
    ):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize("name, backend_type, factory", [
    ("qwen2", Qwen2Backend, tiny_qwen), ("deepseek_v3", MoonlightBackend, _moonlight),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selective_prelude_cache(tmp_path, make_manifest, name, backend_type, factory, dtype):
    path = tmp_path / "model"
    factory().save_pretrained(path)
    data = make_manifest(path, [{
        "ids": IDS[0].tolist(), "loss_mask": MASK[0].int().tolist(), "length": 7,
        "prompt_len": 3, "teacher_span": [3, 7],
    }])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "arch": name, "model_path": str(path), "device": "cpu", "dtype": str(dtype).removeprefix("torch."),
        "base": BASE, "loop": asdict(LOOP), "loss": asdict(LOSS), "seed": 42,
        "seq_len": 12,
    }))
    cache = tmp_path / "anchors"
    train_args = ["--config", str(config), "--data", str(data), "--cache-dir", str(cache)]
    main(["cache", *train_args])
    cached, = cache.glob("*.safetensors")
    assert set(load_file(cached)) == {"anchor"}

    args = dict(device=torch.device("cpu"), dtype=dtype)
    producer = backend_type.from_local(path, core_start=1, phase="cache", **args)
    consumer = backend_type.from_local(path, core_start=1, phase="train", **args)
    assert producer.base.lm_head.weight.is_meta
    assert consumer.base.model.embed_tokens.weight.is_meta
    assert isinstance(producer.layers[1], torch.nn.Identity)
    assert isinstance(consumer.layers[0], torch.nn.Identity)
    with torch.no_grad():
        anchor, _ = producer.prelude(IDS, None, 1)
        torch.testing.assert_close(anchor, load_file(cached)["anchor"], atol=0, rtol=0)
        model = LoopRunner(consumer, LOOP)
        hidden, _ = model.hidden_from_anchor(*consumer.resume_prelude(IDS, anchor, {}, 1), passes=1)
        online = LoopRunner(backend_type.from_local(path, **args), LOOP)
        torch.testing.assert_close(consumer.head(hidden), online(IDS, passes=1), atol=1e-6, rtol=0)
    output = tmp_path / "train.pt"
    main(["train", *train_args, "--steps", "1", "--checkpoint", str(output)])
    assert output.is_file()


def test_hy4_pr_reference_crosses_sliding_window_and_anchor():
    torch.manual_seed(42)
    backend = _hy4().eval()
    model = LoopRunner(backend, LOOP)
    ids = torch.tensor([[0, 2, 11, 25, 19, 32, 8, 45, 7, 12, 4, 18, 11]])
    assert ids.shape[1] > 3 * backend.config.sliding_window
    assert check_pr_parity(model, ids) < 1e-6
