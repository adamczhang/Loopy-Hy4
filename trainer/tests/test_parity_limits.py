"""CPU checks of the parity harness's engine-floor limits on synthetic captures."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "m350_parity.py"
_spec = importlib.util.spec_from_file_location("m350_parity", _TOOL)
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)

ROWS, VOCAB, WIDTH, EXPERTS, TOP_K, STEP = 6, 11, 8, 5, 2, 3


def _capture(root, mode, seed, ids=None, noise=0.0):
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(0)
    (root / "kld").mkdir(parents=True)
    (root / "taps").mkdir()
    tokens = np.arange(ROWS + 1, dtype="<i4") if ids is None else ids
    tokens.tofile(root / "kld" / "tokens.i32")
    (root / "kld" / "kld.json").write_text(json.dumps({
        "rows": ROWS, "n_vocab": VOCAB, "format": "radiance-kld-1", "top": 2,
        "docs": [{"tokens": ROWS + 1}],
    }))
    logits = base.normal(size=(ROWS, VOCAB)) + noise * rng.normal(size=(ROWS, VOCAB))
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    logp.astype("<f2").tofile(root / "kld" / "logp.f16")
    top = np.zeros((ROWS, 2), dtype=[("id", "<i4"), ("logp", "<f4")])
    top["id"][:, 0] = logp.argmax(-1)
    top.tofile(root / "kld" / "top.bin")
    (root / "engine.log").write_text(
        f"I step {STEP} prefill n_seq=1 n_tok={ROWS + 1}  [0] slot=0 q={ROWS + 1} ctx=0\n")
    (root / "moe-mode.txt").write_text(mode + "\n")
    (root / "plan.json").write_text(json.dumps({"max_rows": 256}))

    def write(name, array, dtype):
        array.astype(dtype).tofile(root / "taps" / f"{STEP}--dbg.{name}.bin")

    for name in ("resid.0", "resid.1", "resid_mid.1"):
        value = base.normal(size=(ROWS + 1, WIDTH)) + noise * rng.normal(size=(ROWS + 1, WIDTH))
        write(name, torch.from_numpy(value).bfloat16().view(torch.int16).numpy(), "<i2")
    write("router_logits.1", base.normal(size=(ROWS + 1, EXPERTS)) + noise * rng.normal(size=(ROWS + 1, EXPERTS)), "<f4")
    write("router_topk_idx.1", np.tile(np.arange(TOP_K), (ROWS + 1, 1)), "<i4")
    write("router_topk_w.1", np.full((ROWS + 1, TOP_K), 0.5) + noise * rng.normal(size=(ROWS + 1, TOP_K)), "<f4")
    return parity.Capture(root, torch.device("cpu"), 256)


def test_without_floor_everything_is_zero(tmp_path):
    floor = parity.Floor(_capture(tmp_path / "a", "auto", 1), None)
    assert floor.rel("resid.1", "resid.1", WIDTH) == 0.0
    assert floor.router("router.1", EXPERTS, TOP_K) is None and floor.head() is None
    limits = parity._router_limits(None, parity._PROVISIONAL_TAP)
    assert limits["logits_rel_l2"] == parity._PROVISIONAL_TAP
    assert limits["topk_overlap"] == pytest.approx(1 - parity._PROVISIONAL_ROUTE_MISS)


def test_identical_captures_have_zero_floor(tmp_path):
    floor = parity.Floor(_capture(tmp_path / "a", "auto", 1), _capture(tmp_path / "b", "f16", 2))
    assert floor.rel("resid.1", "resid.1", WIDTH) == 0.0
    update = floor.rel("update.1", "resid.1", WIDTH, source=lambda c: c.tap("resid.0", WIDTH))
    assert update == 0.0
    router = floor.router("router.1", EXPERTS, TOP_K)
    assert router["logits_rel_l2"] == 0.0 and router["topk_overlap"] == 1.0
    assert floor.head() == {"mean_kl": pytest.approx(0.0, abs=1e-6), "top1": 1.0}


def test_floor_scales_limits_and_uses_each_captures_input(tmp_path):
    served = _capture(tmp_path / "a", "auto", 1)
    floor = parity.Floor(served, _capture(tmp_path / "b", "f16", 2, noise=0.05))
    resid = floor.rel("resid.1", "resid.1", WIDTH)
    assert 0.01 < resid < 0.2
    own = floor.rel("update.1", "resid.1", WIDTH, source=lambda c: c.tap("resid.0", WIDTH))
    shared = floor.rel("x", "resid.1", WIDTH, source=lambda c: served.tap("resid.0", WIDTH))
    assert own != shared
    router = floor.router("router.1", EXPERTS, TOP_K)
    limits = parity._router_limits(router, parity._PROVISIONAL_TAP)
    assert limits["logits_rel_l2"] == pytest.approx(max(2 * router["logits_rel_l2"], parity._PROVISIONAL_TAP))
    assert floor.head()["mean_kl"] > 0
    assert set(floor.values) == {"resid.1", "update.1", "x", "router.1", "head"}


def test_floor_capture_must_match(tmp_path):
    served = _capture(tmp_path / "a", "auto", 1)
    with pytest.raises(ValueError, match="same tokens"):
        parity.Floor(served, _capture(tmp_path / "b", "f16", 2, ids=np.arange(1, ROWS + 2, dtype="<i4")))
    with pytest.raises(ValueError, match="auto capture and an f16"):
        parity.Floor(served, _capture(tmp_path / "c", "auto", 2))


def test_router_pass_uses_each_limit():
    limits = {"logits_rel_l2": 0.01, "topk_overlap": 0.97, "matched_weights_rel_l2": 0.02}
    good = {"logits_rel_l2": 0.01, "topk_overlap": 0.97, "matched_weights_rel_l2": 0.02}
    assert parity._router_pass(good, limits)
    for key, bad in (("logits_rel_l2", 0.011), ("topk_overlap", 0.96), ("matched_weights_rel_l2", 0.03)):
        assert not parity._router_pass({**good, key: bad}, limits)
