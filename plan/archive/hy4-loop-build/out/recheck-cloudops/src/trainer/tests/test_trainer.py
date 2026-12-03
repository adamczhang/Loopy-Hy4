import json
from dataclasses import asdict, replace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from loop_trainer.artifacts import load_adapter, read_adapter, restore_checkpoint
from loop_trainer.cli import main
from loop_trainer.config import LoopConfig
from loop_trainer.model import Qwen2Backend
from loop_trainer.objective import LossConfig, training_loss
from loop_trainer.optimizer import OptimizerConfig, cosine_lr_multiplier
from loop_trainer.runner import LoopRunner

BASE = {"repo": "tiny-qwen2", "revision": "seed-42"}
LOOP = LoopConfig(
    core_start=1, core_end=3, T=3, coda_lora_layers=1, entry_rank=8, mixer_rank=6,
    lora_rank=4, activation_checkpointing=True,
)
LOSS = LossConfig(stop_ids=(1, 2), head_chunk_size=3)
IDS = torch.tensor([[4, 5, 6, 7, 8, 9, 2], [6, 11, 4, 5, 6, 9, 2]])
MASK = torch.tensor([[0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)


def tiny_qwen(attn: str | None = None) -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    if attn is not None:
        cfg._attn_implementation = attn
    return Qwen2ForCausalLM(cfg).eval()


def loop_model() -> LoopRunner:
    return LoopRunner(Qwen2Backend(tiny_qwen()), LOOP).train()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_init_matches_stock_and_t1(dtype):
    base = tiny_qwen().to(dtype)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]])
    with torch.no_grad():
        stock = base(IDS, attention_mask=attention_mask, use_cache=False).logits
    model = LoopRunner(Qwen2Backend(base), LOOP).train()
    with torch.no_grad():
        for passes in (1, 2, 3, 5):
            torch.testing.assert_close(
                model(IDS, attention_mask=attention_mask, passes=passes), stock, atol=1e-6, rtol=0,
            )


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_only_adapter_receives_gradients_and_loss_falls(attention, dtype):
    model = LoopRunner(Qwen2Backend(tiny_qwen(attention).to(dtype)), LOOP).train()
    adapter = {id(parameter) for parameter in model.adapter_tensors().values()}
    assert adapter == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert not model.backend.training
    stock = model(IDS, passes=1)
    optimizer = torch.optim.AdamW(model.adapter_tensors().values(), lr=0.005)

    first = training_loss(model, IDS, MASK, LOSS)
    assert first["kl"].item() == 0.0
    assert first["stop"].item() == 0.0
    first["loss"].backward()
    for parameter in model.parameters():
        if id(parameter) in adapter:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        else:
            assert parameter.grad is None
    assert model.workspace_entry.g_state_base.grad.abs().sum() > 0
    optimizer.step()
    for _ in range(5):
        optimizer.zero_grad()
        training_loss(model, IDS, MASK, LOSS)["loss"].backward()
        optimizer.step()
    with torch.no_grad():
        final = training_loss(model, IDS, MASK, LOSS)
        retention = training_loss(model, IDS, torch.zeros_like(MASK), LOSS, answer_mask=MASK, think_mask=MASK)
    assert final["loss"] < first["loss"].detach() - 0.1
    assert retention["ce"] == 0
    assert retention["kl"] > 0
    assert retention["stop"] > 0
    torch.testing.assert_close(model(IDS, passes=1), stock, atol=0, rtol=0)


def test_chunked_objective_matches_unchunked():
    model = loop_model()
    with torch.no_grad():
        model.workspace_entry.g_mix_base.fill_(0.25)
        model.workspace_entry.g_state_base.fill_(0.25)
    chunked = training_loss(model, IDS, MASK, LOSS)
    dense = training_loss(model, IDS, MASK, replace(LOSS, head_chunk_size=IDS.numel()))
    torch.testing.assert_close(chunked, dense)
    grad_chunked = torch.autograd.grad(chunked["loss"], model.workspace_entry.g_state_base)[0]
    grad_dense = torch.autograd.grad(dense["loss"], model.workspace_entry.g_state_base)[0]
    torch.testing.assert_close(grad_chunked, grad_dense)


def contract_shapes():
    width, slots, rank = 32, 7, 4
    shapes = {
        "workspace_entry.entry_a": (8, 2 * width),
        "workspace_entry.entry_b": (width, 8),
        "workspace_entry.norm_s.weight": (width,),
        "workspace_entry.norm_a.weight": (width,),
        "workspace_entry.g_state_base": (width,),
        "workspace_entry.g_mix_base": (width,),
    }
    for name in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
        shapes[f"workspace_entry.{name}"] = (slots, width)
    for i in range(2):
        prefix = f"core_steps.{i}.mixer"
        shapes[f"{prefix}.mix_a"] = (6, width)
        shapes[f"{prefix}.mix_b"] = (width, 6)
        for name in ("norm.weight", "gamma", "delta_kappa"):
            shapes[f"{prefix}.{name}"] = (width,)
        for name in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            shapes[f"{prefix}.{name}"] = (slots, width)
    for prefix in ("core_steps.0.layer", "core_steps.1.layer", "coda.0"):
        for path, in_width, out_width in (
            ("self_attn.q_proj", 32, 32), ("self_attn.k_proj", 32, 16), ("self_attn.v_proj", 32, 16),
            ("self_attn.o_proj", 32, 32), ("mlp.gate_proj", 32, 64), ("mlp.up_proj", 32, 64),
            ("mlp.down_proj", 64, 32),
        ):
            shapes[f"{prefix}.{path}.lora_a"] = (rank, in_width)
            shapes[f"{prefix}.{path}.lora_b"] = (out_width, rank)
            if prefix.startswith("core_steps"):
                shapes[f"{prefix}.{path}.pass_delta"] = (slots, rank)
                shapes[f"{prefix}.{path}.rem_delta"] = (slots, rank)
    return shapes


def test_train_resume_and_export_round_trip(tmp_path, capsys, make_manifest):
    base_path = tmp_path / "base"
    tiny_qwen().save_pretrained(base_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model_path": str(base_path), "base": BASE, "device": "cpu", "dtype": "float32",
        "seq_len": 12, "seed": 42, "learning_rate": 0.02, "checkpoint_every": 1,
        "optimizer": {"warmup_steps": 1}, "loop": asdict(LOOP), "loss": asdict(LOSS),
    }))
    data = make_manifest(base_path, [{
        "ids": ids.tolist(), "length": ids.numel(),
        "prompt_len": 3, "teacher_span": [3, ids.numel()],
        "loss_mask": mask.int().tolist(),
    } for ids, mask in zip(IDS, MASK)])
    resumed, direct = (tmp_path / name for name in ("step2.pt", "direct.pt"))
    train = ["train", "--config", str(config), "--data", str(data)]
    main(train + ["--steps", "2", "--checkpoint", str(direct)])
    intermediate = direct.with_stem("direct-step-1")
    assert intermediate.is_file()
    main(train + ["--steps", "2", "--checkpoint", str(resumed), "--resume", str(intermediate)])
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["step"] for row in logs] == [1, 2, 2]
    assert logs[1]["ce"] == 0.0
    assert logs[1] == logs[2]

    model = loop_model()
    optimizer = torch.optim.AdamW(model.adapter_tensors().values())
    assert restore_checkpoint(resumed, model, optimizer, base=BASE) == 2
    assert {state["step"].item() for state in optimizer.state.values()} == {2.0}

    exported = tmp_path / "ckpt_final.safetensors"
    main(["export", "--checkpoint", str(resumed), "--output", str(exported)])
    tensors, cfg = read_adapter(exported)
    assert {key: tuple(tensor.shape) for key, tensor in tensors.items()} == contract_shapes()
    assert {tensor.dtype for tensor in tensors.values()} == {torch.float32}
    assert cfg == {
        "core_start": 1, "core_end": 3, "coda_lora_layers": 1,
        "lora_rank": 4, "lora_alpha": 32.0, "mixer_rank": 6, "entry_rank": 8,
        "per_pass_conditioning": True, "mode": "gated_workspace", "loop_cd_omega": 0,
        "t_max": 3, "arch": "qwen2", "hidden_size": 32, "hc_mult": 1, "norm_eps": 1e-6,
        "engram_rule": "anchor", "route_rule": "fresh", "base": BASE,
    }
    reloaded = loop_model()
    load_adapter(exported, reloaded, base=BASE)
    torch.testing.assert_close(model.adapter_tensors(), reloaded.adapter_tensors(), atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(model(IDS), reloaded(IDS), atol=0, rtol=0)

    rejected = tmp_path / "below-floor.pt"
    with pytest.raises(RuntimeError, match="below floor"):
        main(train + [
            "--steps", "2", "--checkpoint", str(rejected), "--resume", str(intermediate),
            "--min-tokens-per-second", "1e12",
        ])
    assert not rejected.exists()


def test_stop_after_preserves_schedule_and_resume(tmp_path, capsys, make_manifest):
    base_path = tmp_path / "base"
    tiny_qwen().save_pretrained(base_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "model_path": str(base_path), "base": BASE, "device": "cpu", "dtype": "float32",
        "seq_len": 12, "seed": 42, "learning_rate": 0.02,
        "optimizer": {"warmup_steps": 1}, "loop": asdict(LOOP), "loss": asdict(LOSS),
    }))
    data = make_manifest(base_path, [{
        "ids": IDS[0].tolist(), "length": 7, "prompt_len": 3,
        "teacher_span": [3, 7], "loss_mask": MASK[0].int().tolist(),
    }])
    command = ["train", "--config", str(cfg), "--data", str(data),
               "--steps", "8", "--checkpoint-every", "1"]
    pilot, resumed, uninterrupted = (tmp_path / f"{name}.pt" for name in ("pilot", "next", "direct"))

    main(command + ["--stop-after", "3", "--checkpoint", str(pilot)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert rows[-1]["lr_mult"] == cosine_lr_multiplier(2, 8, OptimizerConfig(warmup_steps=1))
    assert rows[-1]["lr_mult"] != cosine_lr_multiplier(2, 3, OptimizerConfig(warmup_steps=1))
    assert (tmp_path / "pilot-step-1.pt").is_file()
    assert (tmp_path / "pilot-step-2.pt").is_file()
    assert not (tmp_path / "pilot-step-3.pt").exists()
    assert torch.load(pilot, weights_only=True)["step"] == 3

    main(command + ["--stop-after", "4", "--checkpoint", str(resumed), "--resume", str(pilot)])
    resumed_row = json.loads(capsys.readouterr().out)
    main(command + ["--stop-after", "4", "--checkpoint", str(uninterrupted)])
    direct_rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert resumed_row == direct_rows[-1]
    assert torch.load(resumed, weights_only=True)["step"] == 4
    with pytest.raises(ValueError, match="--stop-after"):
        main(command + ["--stop-after", "3", "--checkpoint", str(resumed), "--resume", str(pilot)])
