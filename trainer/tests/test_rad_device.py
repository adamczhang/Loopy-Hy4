"""Optional m350 gates against the same row decoder used by the trainer."""

import os
from collections import defaultdict
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loop_trainer.rad import RadFile
from loop_trainer.rad_decode import decode_rows


_EXPERTS = [
    ("gate_up", "2.5", 0), ("gate_up", "3.5", 5), ("gate_up", "4", 511),
    ("down", "3", 0), ("down", "3.5", 0), ("down", "4.5", 511),
]
_TRUNK = [
    ("blk.11.attn_q_a.weight", 251, 14),          # trellis run 256
    ("blk.11.ffn_gate_up_shexp.weight", 121, 14),  # trellis run 128
    ("blk.0.ffn_gate_up.weight", -131, 131),
    ("blk.0.ffn_down.weight", 17, 8),
    ("blk.11.attn_kv_a.weight", 7, 4),
    ("blk.11.attn_output.weight", 17, 8),
    ("blk.11.hc_attn.fn", 1, 4),
    ("blk.31.engram_table.weight", -10, 10),
    ("output.weight", 17, 8),
]


@pytest.fixture(scope="module")
def rad():
    path = os.getenv("HY4_M350_RAD")
    if not path or not Path(path).is_file():
        pytest.skip("Set HY4_M350_RAD to the m350 container")
    with RadFile(path) as container:
        yield container


def _entry(rad, kind, rate, expert):
    return next(entry for entry in rad.tensors.values()
                if entry.name.endswith(f".ffn_{kind}_exps.{expert}.weight")
                and entry.encoding.transform == f"mad/h128/k{rate}")


def _ranges(entry):
    rows = entry.shape[0]
    return [(start, 131) for start in (0, rows // 2 - 5, rows - 131)]


def test_triton_m350_inventory(rad):
    pytest.importorskip("triton")
    from loop_trainer.rad_triton import _layout

    experts = [entry for entry in rad.tensors.values()
               if entry.name.startswith("blk.") and
               (".ffn_gate_up_exps." in entry.name or ".ffn_down_exps." in entry.name)]
    assert len(experts) == 41 * 512 * 2
    groups = defaultdict(set)
    for entry in experts:
        groups[entry.name.rsplit(".", 2)[0]].add(_layout(entry))
    assert len(groups) == 41 * 2 and all(len(layouts) == 1 for layouts in groups.values())
    assert {_layout(entry) for entry in experts} == {
        (int(float(rate) * 8), kind == "gate_up") for kind, rate, _ in _EXPERTS
    }


def test_grouped_routes_pack_unbalanced_experts_and_ignore_sentinel():
    from loop_trainer.rad_weights import _expert_routes, _weighted_routes

    ids = torch.tensor([[3, 0]] * 17 + [[1, 4]])
    order, hits, tiles = _expert_routes(ids, 4)
    assert hits == (0, 1, 3)
    assert tiles.tolist() == [[0, 0, 16], [0, 16, 17], [1, 17, 18], [2, 18, 34], [2, 34, 35]]
    packed = order.float()[:, None]
    actual = _weighted_routes(torch.zeros(18, 1), ids, order, packed)
    expected = torch.arange(36, dtype=torch.float32).view_as(ids)
    expected[-1, -1] = 0
    torch.testing.assert_close(actual[:, 0], expected.sum(1))


@pytest.mark.parametrize(("kind", "rate", "expert"), _EXPERTS)
def test_triton_m350_matches_reference(rad, kind, rate, expert):
    if os.getenv("HY4_REQUIRE_GPU") == "1":
        assert torch.cuda.is_available(), "The scheduled device gate requires an accessible GPU"
        __import__("triton")
    if not torch.cuda.is_available():
        pytest.skip("Triton parity requires a GPU")
    pytest.importorskip("triton")
    from loop_trainer.rad_weights import RadExperts, RadWeightProvider, _expert

    # Stage two full layer banks for each rate in separate iterations to cover records across
    # the 16-entry staging boundary and independently verify the production pair launch.
    prefixes = sorted({entry.name.split(".ffn_")[0] + "." for entry in rad.tensors.values()
                       if entry.name.endswith(f".ffn_{kind}_exps.{expert}.weight")
                       and entry.encoding.transform == f"mad/h128/k{rate}"})
    assert len(prefixes) >= 2
    device = torch.device("cuda", torch.cuda.current_device())
    chosen = (0, 15, 16, 511)
    for prefix in (prefixes[0], prefixes[-1]):
        provider = RadWeightProvider(rad, device, torch.bfloat16, expert_decode="triton")
        template = SimpleNamespace(
            num_experts=512, gate_up_proj=torch.empty(512, 3072, 1536, device="meta"),
            down_proj=torch.empty(512, 1536, 1536, device="meta"), swiglu_limit=7.0,
        )
        bank = RadExperts(provider, prefix, template)
        entries = bank.gate_up if kind == "gate_up" else bank.down
        for expert_id in chosen:
            entry = entries[expert_id]
            for start, count in _ranges(entry):
                expected = decode_rows(rad, entry, start, start + count)
                for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
                    actual = torch.empty((count, entry.shape[-1]), dtype=dtype, device=device)
                    provider.decode_into(actual, entry, start, start + count)
                    assert actual.isfinite().all()
                    torch.testing.assert_close(actual.cpu().view(bits), expected.to(dtype).view(bits), atol=0, rtol=0)

        cpu_pairs = [[decode_rows(rad, pair[i], 0, pair[i].shape[0]) for pair in (bank.gate_up, bank.down)]
                     for i in chosen]
        for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
            scratch = tuple(torch.empty_like(x, device=device, dtype=dtype) for x in cpu_pairs[0])
            for expert_id, pair in zip(chosen, cpu_pairs):
                bank.decode_pair(expert_id, scratch)
                for actual, expected in zip(scratch, pair):
                    torch.testing.assert_close(actual.cpu().view(bits), expected.to(dtype).view(bits), atol=0, rtol=0)
            del scratch

        pairs = tuple(torch.empty((len(chosen), *x.shape), device=device, dtype=torch.bfloat16)
                      for x in cpu_pairs[0])
        provider._device_experts.decode_hits(bank.gate_up, bank.down, torch.tensor(chosen, device=device), pairs)
        for j, reference in enumerate(cpu_pairs):
            for actual, expected in zip(pairs, reference):
                torch.testing.assert_close(actual[j].cpu().view(torch.int16),
                                           expected.bfloat16().view(torch.int16), atol=0, rtol=0)

        # Exercise grouped forward and backward with unbalanced expert groups and a sentinel.
        generator = torch.Generator().manual_seed(73)
        x = torch.randn(19, 1536, generator=generator).to(device=device, dtype=torch.bfloat16).requires_grad_()
        routes = torch.tensor([[0, 511]] * 18 + [[16, 512]], device=device)
        weights = torch.full((19, 2), 0.5, device=device, requires_grad=True)
        y = bank(x, routes, weights)
        first = _expert(x[:18], pairs[0][0], pairs[1][0], bank.limit)
        second = _expert(x[:18], pairs[0][3], pairs[1][3], bank.limit)
        last = _expert(x[18:], pairs[0][2], pairs[1][2], bank.limit)
        expected = torch.cat(((first * weights[:18, :1]).bfloat16() + (second * weights[:18, 1:]).bfloat16(),
                              (last * weights[18:, :1]).bfloat16()))
        torch.testing.assert_close(y, expected, atol=0.015, rtol=0.02)
        got = torch.autograd.grad(y.float().square().sum(), (x, weights))
        want = torch.autograd.grad(expected.float().square().sum(), (x, weights))
        for actual, target in zip(got, want):
            torch.testing.assert_close(actual, target, atol=0.06, rtol=0.04)
        del y, got, want, bank, provider


def test_engine_decode_dump_matches_reference(rad, tmp_path):
    binary = os.getenv("HY4_RAD_DECODE_DUMP")
    if not binary:
        pytest.skip("Set HY4_RAD_DECODE_DUMP to the engine-linked rad-decode-dump executable")
    # The 46 real-tensor cases of test_rad.py (16 trunk slices; 10 experts x first/middle/last),
    # plus this file's own trunk and expert slices.
    from test_rad import M350_EXPERT_CASES, M350_TRUNK_CASES

    trunk = list(dict.fromkeys([*M350_TRUNK_CASES, *_TRUNK]))
    cases = [(rad.tensors[name], start, count) for name, start, count in trunk]
    for spec in dict.fromkeys([*M350_EXPERT_CASES, *_EXPERTS]):
        entry = _entry(rad, *spec)
        cases.extend((entry, start, count) for start, count in _ranges(entry))
    assert len(cases) >= 46
    paths = [tmp_path / f"{i}.f32" for i in range(len(cases))]
    args = [binary, str(rad.path)]
    for (entry, start, count), path in zip(cases, paths):
        args.extend((entry.name, str(start), str(count), str(path)))
    subprocess.run(args, check=True)
    for (entry, start, count), path in zip(cases, paths):
        if start < 0:
            start += entry.shape[0]
        expected = decode_rows(rad, entry, start, start + count).numpy().view(np.uint32)
        actual = np.fromfile(path, dtype="<u4").reshape(count, entry.shape[-1])
        np.testing.assert_array_equal(actual, expected, err_msg=f"{entry.name} at {start}")
