"""CPU guards for packed expert staging: what is staged, when, and how many bytes stay resident."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loop_trainer.hy4_rad import _loads_layer_at_build
from loop_trainer.rad import F16, U32

pytest.importorskip("triton")
from loop_trainer.rad_triton import TritonExperts  # noqa: E402
from loop_trainer.rad_weights import RadExperts  # noqa: E402


def test_parity_build_loads_no_layers():
    # The layer-wise parity harness loads, runs and releases one layer at a time. A build that
    # loads layers up front staged every core-and-coda expert bank (52 GB) and ran out of memory.
    for i in range(42):
        assert not _loads_layer_at_build("parity", i, 11)
        assert _loads_layer_at_build("online", i, 11)
        assert _loads_layer_at_build("train", i, 11) == (i >= 11)
        assert _loads_layer_at_build("cache", i, 11) == (i < 11)
    with pytest.raises(ValueError):
        _loads_layer_at_build("parity-typo", 0, 11)


def _entry(name, rows, cols, split):
    roles = {"record": U32, "suh": F16, "svh": F16, **({"suh.1": F16} if split else {})}
    return SimpleNamespace(
        name=name, shape=(rows, cols),
        encoding=SimpleNamespace(scheme="exl3i", transform="mad/h128/k2.5" if split else "mad/h128/k3"),
        planes={role: SimpleNamespace(encoding=SimpleNamespace(dtype=dtype)) for role, dtype in roles.items()},
    )


class _FakeRad:
    """Deterministic plane contents keyed by tensor and role."""

    def plane_array(self, entry, role):
        rows, cols = entry.shape
        words = 20 if "suh.1" in entry.planes else 24
        size = {"record": rows // 16 * (cols // 16) * words, "suh": cols, "suh.1": cols, "svh": rows}[role]
        seed = sum(map(ord, entry.name + role))
        values = (np.arange(size, dtype=np.uint32) * 2654435761 + seed) & 0x7BFF
        return values.astype(np.uint32 if role == "record" else np.uint16).view(
            np.uint32 if role == "record" else np.float16)


def _bank(layer, experts=4):
    gate = tuple(_entry(f"blk.{layer}.ffn_gate_up_exps.{i}.weight", 256, 128, True) for i in range(experts))
    down = tuple(_entry(f"blk.{layer}.ffn_down_exps.{i}.weight", 128, 128, False) for i in range(experts))
    return gate, down


def _expected_bytes(entries):
    total = 0
    for entry in entries:
        rows, cols = entry.shape
        split = "suh.1" in entry.planes
        words = 20 if split else 24
        total += rows // 16 * (cols // 16) * words * 4 + 2 * (cols + rows + (cols if split else 0))
    return total


def test_register_stages_nothing_and_release_frees_everything():
    staging = TritonExperts(torch.device("cpu"))
    rad = _FakeRad()
    gate, down = _bank(3)
    keys = staging.register(rad, gate), staging.register(rad, down)
    assert staging.staged_bytes == 0
    assert staging.registered_bytes == _expected_bytes(gate) + _expected_bytes(down)
    staging.lease(*keys)
    assert staging.staged_bytes == staging.registered_bytes == staging.peak_staged_bytes
    packed = staging._entries[gate[1].name]
    np.testing.assert_array_equal(packed.record.numpy(), rad.plane_array(gate[1], "record").view(np.int32))
    np.testing.assert_array_equal(packed.second.numpy(), rad.plane_array(gate[1], "suh.1"))
    staging.release(gate)
    staging.release(down)
    assert staging.staged_bytes == staging.registered_bytes == 0
    assert not staging._entries and not staging._groups


def test_budget_evicts_least_recently_leased_and_restages_identically():
    rad = _FakeRad()
    banks = [_bank(layer) for layer in (11, 12, 13)]
    one = _expected_bytes(banks[0][0]) + _expected_bytes(banks[0][1])
    staging = TritonExperts(torch.device("cpu"), budget_bytes=2 * one)
    keys = [(staging.register(rad, gate), staging.register(rad, down)) for gate, down in banks]
    assert staging.staged_bytes == 0
    for pair in keys:
        staging.lease(*pair)
        assert staging.staged_bytes <= staging.budget_bytes
    assert staging.peak_staged_bytes == 2 * one
    assert not staging.contains_staged(banks[0][0][0])  # layer 11 was least recently leased
    before = staging._entries[banks[1][1][2].name].record.clone()
    staging.lease(*keys[0])  # evicts layer 12, re-stages 11 from its host copy
    assert not staging.contains_staged(banks[1][0][0])
    staging.lease(*keys[1])
    np.testing.assert_array_equal(staging._entries[banks[1][1][2].name].record.numpy(), before.numpy())
    assert staging.stage_count == 10 and staging.peak_staged_bytes == 2 * one
    # A lease larger than the budget still stages the leased banks, alone.
    tight = TritonExperts(torch.device("cpu"), budget_bytes=0)
    pairs = [(tight.register(rad, gate), tight.register(rad, down)) for gate, down in banks]
    for pair in pairs:
        tight.lease(*pair)
        assert tight.staged_bytes == one
    for gate, down in banks:
        staging.release(gate)
        staging.release(down)
    assert staging.staged_bytes == staging.registered_bytes == 0


def _rad_experts(staging, layer=5):
    gate, down = _bank(layer)
    entries = {entry.name: entry for entry in (*gate, *down)}
    provider = SimpleNamespace(rad=_FakeRad(), _device_experts=staging, entry=lambda name, shape: entries[name])
    template = SimpleNamespace(num_experts=4, swiglu_limit=7.0,
                               gate_up_proj=torch.empty(4, 256, 128, device="meta"),
                               down_proj=torch.empty(4, 128, 128, device="meta"))
    return RadExperts(provider, f"blk.{layer}.", template), gate, down


def test_rad_experts_register_lazily_with_a_budget():
    staging = TritonExperts(torch.device("cpu"), budget_bytes=1 << 30)
    experts, gate, down = _rad_experts(staging)
    assert staging.staged_bytes == 0 and staging.registered_bytes == _expected_bytes(gate) + _expected_bytes(down)
    experts.release()
    assert staging.registered_bytes == 0


def test_rad_experts_stage_at_load_without_a_budget():
    # S1: with no budget (the MI300X config and the parity harness), banks are staged when the
    # layer loads, gate/up before down, as at 3cf3d79, so their device allocations precede any
    # activation of the first training step instead of interleaving with it.
    staging = TritonExperts(torch.device("cpu"))
    uploads = []
    upload = staging._upload
    staging._upload = lambda bank: (uploads.append(bank.groups[0][-1][0].name), upload(bank))
    experts, gate, down = _rad_experts(staging)
    assert uploads == [gate[0].name, down[0].name]
    assert staging.stage_count == 2
    assert staging.staged_bytes == staging.registered_bytes == _expected_bytes(gate) + _expected_bytes(down)
    assert all(staging.contains_staged(entry) for entry in (*gate, *down))
    staging.lease(staging.bank_key(gate[0]), staging.bank_key(down[0]))  # a decode's lease is a no-op
    assert staging.stage_count == 2
    experts.release()
    assert staging.staged_bytes == staging.registered_bytes == 0
