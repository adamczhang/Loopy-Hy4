import ctypes as C
import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loop_trainer.cli import _base_identity, main
from loop_trainer.data import TrainingData
from loop_trainer.hy4_rad import _build_backend, _config
from loop_trainer.rad import E4M3, RadFile
from loop_trainer.rad_decode import decode_engram_rows, decode_rows
from loop_trainer.rad_weights import RadExperts, RadWeightProvider


# Oracles from the current engine's sources (read-only): stock Radiance v2.4.1 for the trunk formats,
# keptn's plugin r3.2 + hy4-loop (commit 8452620) for EXL3-V3.
_RADIANCE = Path(os.environ.get("HY4_RADIANCE_SRC", "/run/media/adam-zhang/LAB/Projects/Radiance"))
_KEPTN = Path(os.environ.get("HY4_KEPTN_SRC", "/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn"))
_M350 = Path("/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad")


@pytest.fixture(scope="module")
def m350():
    path = Path(os.environ.get("HY4_M350_RAD", _M350))
    if not path.is_file():
        pytest.skip("Set HY4_M350_RAD to run tests on the real m350 container")
    with RadFile(path) as rad:
        yield rad


@pytest.fixture
def small_rad(tmp_path):
    """Minimal RAD2 with one two-row FP32 weight."""
    strings = b"\0hyv4flash\0toy.weight\0"
    str_off = 248
    dir_off = str_off + len(strings)
    plane_off = dir_off + 136
    enc_off = plane_off + 16
    data_off = enc_off + 568
    data = struct.pack("<4f", -0.0, 0.5, -0.75, 1.0)
    header = struct.pack("<II30Q", 0x31444152, 2, data_off + len(data),
                         1, 0, 0, 0, 0, str_off, len(strings), 0, 0, dir_off, 1,
                         plane_off, 1, enc_off, 1, 0, 0, 0, 0, data_off, len(data), *[0] * 8)
    entry = struct.pack("<3Q2I6q3iI5Q", 11, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0,
                        -1, -1, -1, 1, 0, data_off, len(data), 0, 0)
    encoding = struct.pack("<24s24si4x", b"plain", b"", 1)
    encoding += struct.pack("<24s2I4q", b"codes", 1, 0, 1, 1, 0, 0) + bytes(64 * 7)
    path = tmp_path / "toy.rad"
    path.write_bytes(header + strings + entry + struct.pack("<2Q", data_off, len(data)) + encoding + data)
    return path


def test_rad_readonly_checksum_and_bounds(small_rad):
    digest = hashlib.sha256(small_rad.read_bytes()).hexdigest()
    with RadFile(small_rad, expected_sha256=digest) as rad:
        entry = rad.tensors["toy.weight"]
        assert (rad.arch, entry.format_id, entry.shape) == ("hyv4flash", 0, (2, 2))
        raw = rad.plane_array(entry, "codes")
        with pytest.raises(ValueError, match="read-only"):
            raw[0] = 1
        del raw
        assert torch.signbit(decode_rows(rad, entry, 0, 1))[0, 0]
        with pytest.raises(ValueError, match="row range"):
            decode_rows(rad, entry, 1, 3)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        RadFile(small_rad, expected_sha256="a" * 64)
    bad = bytearray(small_rad.read_bytes())
    bad[4] = 1
    small_rad.write_bytes(bad)
    with pytest.raises(ValueError, match="RAD2"):
        RadFile(small_rad)
    assert _base_identity({"base": "rad", "base_repo": "keptn/hy4-flash-exl3",
                           "base_revision": "39c05295", "rad_sha256": digest})["sha256"] == digest


def test_rad_verification_marker_reuses_matching_file_and_refreshes(tmp_path, small_rad, monkeypatch):
    digest = hashlib.sha256(small_rad.read_bytes()).hexdigest()
    stamps = tmp_path / "state"
    file_digest = hashlib.file_digest
    hashes = []

    def track(file, algorithm):
        hashes.append(file.name)
        return file_digest(file, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", track)

    def verify(revision="rev1", *, force_recheck=False):
        with RadFile(small_rad, expected_sha256=digest, verification_dir=stamps,
                     revision=revision, force_recheck=force_recheck):
            pass

    verify()
    verify()
    assert len(hashes) == 1
    marker, = stamps.glob("*.json")
    record = json.loads(marker.read_text())
    stat = small_rad.stat()
    assert (record["size"], record["mtime_ns"], record["revision"]) == (stat.st_size, stat.st_mtime_ns, "rev1")
    verify(force_recheck=True)
    verify("rev2")
    os.utime(small_rad, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    verify("rev2")
    assert len(hashes) == 4
    small_rad.write_bytes(small_rad.read_bytes()[:-1] + b"!")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify("rev2")


def test_cli_force_rad_verification_flag(monkeypatch):
    received = []
    monkeypatch.setattr("loop_trainer.cli._prepare_cache", lambda args: received.append(args.verify_rad_sha256))
    main(["cache", "--config", "config.json", "--data", "data", "--cache-dir", "cache", "--verify-rad-sha256"])
    assert received == [True]


@pytest.mark.parametrize(("metadata", "error"), [
    ({"gated_mla": "0"}, "Expected iHC"),
    ({"swa_v_head_dim": "64", "v_head_dim": "256"}, "sliding-window dimension override"),
])
def test_rad_metadata_rejects_unsupported_architecture_options(metadata, error):
    text = {f"text_config.{key}": value for key, value in metadata.items()}
    rad = SimpleNamespace(arch="hyv4flash", metadata={"model_type": "hy_v4_flash", **text})
    with pytest.raises(ValueError, match=error):
        _config(rad)


def test_training_data_enforces_pinned_tokenizer(make_manifest, tmp_path):
    document = {"ids": [1, 2], "length": 2, "prompt_len": 1, "teacher_span": [1, 2], "loss_mask": [0, 1]}
    manifest = make_manifest(tmp_path, [document])
    data = {"tokenizer_dir": tmp_path, "seq_len": 12, "stop_ids": (2,)}
    with pytest.raises(ValueError, match="do not match the run config"):
        TrainingData.open(manifest, tokenizer_sha256={"tokenizer.json": "a" * 64}, **data)
    digest = hashlib.sha256(b"{}").hexdigest()
    assert TrainingData.open(manifest, tokenizer_sha256={"tokenizer.json": digest}, **data)


def _compile(args):
    subprocess.run(args, check=True, capture_output=True, text=True)


@pytest.fixture(scope="module")
def trunk_oracle(tmp_path_factory):
    if not shutil.which("c++") or not (_RADIANCE / "libquant/lq_grid.cpp").is_file():
        pytest.skip("Standalone trunk oracle needs a C++ compiler and stock Radiance's source")
    root = tmp_path_factory.mktemp("trunk-oracle")
    grid = (_RADIANCE / "libquant/lq_grid.cpp").read_text()
    rb_start = grid.index("inline float rb_round")
    rb_end = grid.index("\n}", rb_start) + 2
    grid_start = grid.index("int grid_tcq_decode(")
    grid_end = grid.index("\nfloat grid_decode(", grid_start)
    (root / "trellis.inc").write_text(grid[rb_start:rb_end] + "\n" + grid[grid_start:grid_end])
    library = root / "trunk.so"
    _compile(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
              "-I", str(root), "-I", str(_RADIANCE / "abi"), "-I", str(_RADIANCE / "core/format"),
              "-I", str(_RADIANCE / "libquant"), str(Path(__file__).with_name("rad_trunk_oracle.cpp")),
              str(_RADIANCE / "core/format/encoding.cpp"), "-o", str(library)])
    decode = C.CDLL(str(library)).decode_trunk
    decode.argtypes = [C.c_char_p, *[C.c_int64] * 4, C.POINTER(C.c_void_p), C.c_void_p]
    decode.restype = C.c_int
    return decode


M350_TRUNK_CASES = [
    ("blk.11.attn_q_a.weight", 256, 256),
    ("blk.11.attn_q_nope.weight", 128, 128),
    ("blk.0.attn_q_rope.weight", 0, 8),
    ("blk.0.attn_gate.weight", 0, 8),
    ("blk.11.attn_output.weight", 17, 8),
    ("output.weight", 17, 8),
    ("blk.11.engram_table.weight", 10312278, 10),
    ("blk.31.engram_table.weight", -10, 10),
    ("blk.11.attn_kv_a.weight", 7, 4),
    ("blk.11.hc_attn.fn", 1, 4),
    ("blk.11.ffn_gate_up_shexp.weight", 121, 14),
    ("blk.11.ffn_down_shexp.weight", 17, 8),
    ("blk.11.ffn_latent_in.weight", 121, 14),
    ("blk.11.ffn_latent_out.weight", 23, 8),
    ("blk.0.ffn_gate_up.weight", -131, 131),
    ("blk.0.ffn_down.weight", 17, 8),
]
M350_EXPERT_CASES = [
    ("gate_up", "2.5", 0), ("gate_up", "3.5", 5), ("gate_up", "4", 511),
    ("down", "3", 0), ("down", "3.5", 0), ("down", "4.5", 511),
    ("gate_up", "2.5", 300), ("gate_up", "4", 77), ("down", "3.5", 400), ("down", "4.5", 3),
]
M350_EXPERT_POSITIONS = ["first", "middle", "last"]


@pytest.mark.parametrize(("name", "start", "count"), M350_TRUNK_CASES)
def test_m350_trunk_bitwise(m350, trunk_oracle, name, start, count):
    entry = m350.tensors[name]
    if start < 0:
        start += entry.shape[0]
    cols = entry.shape[-1]
    run = entry.planes["trellis"].encoding.block[0] if entry.encoding.scheme == "trellis" else 0
    oracle_start = start // run * run if run else start
    oracle_stop = min(entry.shape[0], (start + count + run - 1) // run * run) if run else start + count
    oracle_rows = oracle_stop - oracle_start
    arrays = []
    for role, plane in entry.planes.items():
        values = m350.plane_array(entry, role)
        if plane.encoding.kind == 0 and plane.encoding.block[0] == 1:
            row_size = values.size // entry.shape[0]
            values = values[oracle_start * row_size:oracle_stop * row_size]
        arrays.append(values.copy())
    del values
    # Give the C oracle a row-local view, avoiding a full copy/map of huge Engram planes.
    pointers = (C.c_void_p * len(arrays))(*(array.ctypes.data for array in arrays))
    expected = np.empty((oracle_rows, cols), dtype=np.float32)
    descriptor = m350.encoding_record(entry.format_id)
    assert trunk_oracle(descriptor, oracle_rows, cols, 0, oracle_rows, pointers, expected.ctypes.data) == 0
    expected = expected[start - oracle_start:start - oracle_start + count]
    result = decode_rows(m350, entry, start, start + count)
    np.testing.assert_array_equal(result.numpy().view(np.uint32), expected.view(np.uint32))
    if entry.planes["codes"].encoding.dtype == E4M3:
        rows = torch.tensor([[start + 2, start + 1, start + 2]])
        gathered = decode_engram_rows(m350, entry, rows)
        np.testing.assert_array_equal(gathered.numpy().view(np.uint32), expected[[[2, 1, 2]]].view(np.uint32))


class _Exl3View(C.Structure):
    _fields_ = [("rows", C.c_int64), ("cols", C.c_int64), ("m", C.c_int), ("cb", C.c_int),
                ("record", C.c_void_p), ("suh", C.c_void_p), ("suh1", C.c_void_p), ("svh", C.c_void_p)]


@pytest.fixture(scope="module")
def expert_oracle(tmp_path_factory):
    source = _KEPTN / "common/exl3import/common"
    if not shutil.which("cc") or not source.is_dir():
        pytest.skip("Standalone EXL3 oracle needs a C compiler and keptn's source")
    library = tmp_path_factory.mktemp("expert-oracle") / "exl3.so"
    _compile(["cc", "-std=c99", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
              str(source / "exl3i_decode.c"), str(source / "exl3_decode.c"),
              "-lm", "-pthread", "-o", str(library)])
    decode = C.CDLL(str(library)).exl3i_decode_rows
    decode.argtypes = [C.POINTER(_Exl3View), C.c_int64, C.c_int64, C.c_void_p]
    decode.restype = C.c_int
    return decode


@pytest.mark.parametrize(("kind", "rate", "expert"), M350_EXPERT_CASES)
@pytest.mark.parametrize("position", M350_EXPERT_POSITIONS)
def test_m350_experts_bitwise(m350, expert_oracle, kind, rate, expert, position):
    entry = next(item for item in m350.tensors.values()
                 if item.name.endswith(f".ffn_{kind}_exps.{expert}.weight")
                 and item.encoding.transform == f"mad/h128/k{rate}")
    rows, cols = entry.shape
    start = {"first": 0, "middle": rows // 2 - 5, "last": rows - 131}[position]
    arrays = [m350.plane_array(entry, role).copy() if role in entry.planes else None
              for role in ("record", "suh", "suh.1", "svh")]
    view = _Exl3View(rows, cols, int(float(rate) * 16), 0,
                     *(value.ctypes.data if value is not None else None for value in arrays))
    expected = np.empty((131, cols), dtype=np.float32)
    assert expert_oracle(C.byref(view), start, expected.shape[0], expected.ctypes.data) == 0
    result = decode_rows(m350, entry, start, start + expected.shape[0])
    np.testing.assert_array_equal(result.numpy().view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("phase", ["cache", "train", "online"])
def test_m350_loader_maps_real_inventory(m350, phase):
    class Inventory(RadWeightProvider):
        def read(self, entry, *, device, dtype):
            # Keep one real quantized projection and validate the rest of the shapes cheaply.
            if len(entry.shape) > 1 and entry.name != "blk.11.ffn_latent_in.weight":
                return torch.empty(entry.shape, device="meta", dtype=dtype)
            return super().read(entry, device=device, dtype=dtype)

    provider = Inventory(m350, torch.device("cpu"), torch.bfloat16)
    backend = _build_backend(provider, 11, phase)
    assert len(backend.layers) == 42
    assert not any(parameter.requires_grad for parameter in backend.parameters())
    assert backend.lm_head.weight.dtype == torch.float32
    if phase != "cache":
        assert isinstance(backend.layers[11].mlp.experts, RadExperts)
        assert len(backend.layers[11].mlp.experts.gate_up) == 512
        projection = backend.layers[11].mlp.pre_expert_proj
        assert projection.weight.device.type == "cpu" and projection.weight.dtype == torch.bfloat16
        assert projection.weight.isfinite().all() and projection.weight.abs().max() > 0
    assert not backend.layers[11].engram_layer.fp8_embedding
    assert not backend.layers[21].engram_layer.fp8_embedding
    if phase != "train":
        memory = backend.layers[11].engram_layer
        rows = memory.lookup(torch.tensor([[[120002, 120002, 120002]]]))
        assert rows.shape == (1, 1, 1536)
        assert rows.dtype == torch.bfloat16 and rows.isfinite().all()


def test_m350_parity_build_reads_no_decoder_layer(m350):
    reads = []

    class Inventory(RadWeightProvider):
        def read(self, entry, *, device, dtype):
            reads.append(entry.name)
            if ".engram_" in entry.name:
                return super().read(entry, device=device, dtype=dtype)
            return torch.empty(entry.shape, device="meta", dtype=dtype)

    backend = _build_backend(Inventory(m350, torch.device("cpu"), torch.bfloat16), 11, "parity")
    assert not any(isinstance(getattr(layer.mlp, "experts", None), RadExperts) for layer in backend.layers)
    assert not [name for name in reads if name.startswith("blk.") and ".engram_" not in name]


def test_frozen_experts_redecode_and_preserve_router_gradients():
    torch.manual_seed(5)
    gate_up, down = torch.randn(2, 6, 2), torch.randn(2, 2, 3)

    class Bank(RadWeightProvider):
        def __init__(self):
            super().__init__(None, torch.device("cpu"), torch.float32)
            self.calls = []

        def entry(self, name, shape):
            bank = gate_up if "gate_up" in name else down
            value = bank[int(name.split(".")[-2])]
            assert value.shape == shape
            return value

        def decode_into(self, out, entry, start, stop):
            self.calls.append(out.data_ptr())
            out.copy_(entry[start:stop])

    provider = Bank()
    template = SimpleNamespace(num_experts=2, gate_up_proj=gate_up, down_proj=down, swiglu_limit=0.5)
    experts = RadExperts(provider, "blk.11.", template)
    x = torch.randn(3, 2, requires_grad=True)
    weights = torch.randn(3, 2, requires_grad=True)
    choices = torch.tensor([[0, 1], [1, 2], [2, 2]])  # 2 is the masked-route sentinel
    with torch.inference_mode():
        experts(x, choices, weights)
    assert len(provider.calls) == 4
    actual = checkpoint(experts, x, choices, weights, use_reentrant=False)
    assert len(provider.calls) == 8 and not list(experts.parameters())
    expected = []
    for row, choice, scales in zip(x, choices, weights):
        result = torch.zeros_like(row)
        for expert, scale in zip(choice, scales):
            if expert < 2:
                gate, up = F.linear(row, gate_up[expert]).chunk(2)
                result = result + scale * F.linear(F.silu(gate.clamp(max=0.5)) * up.clamp(-0.5, 0.5), down[expert])
        expected.append(result)
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected)
    expected_grad = torch.autograd.grad(expected.sum(), (x, weights))
    actual_grad = torch.autograd.grad(actual.sum(), (x, weights))
    assert len(provider.calls) == 16  # inference, forward, checkpoint replay, backward
    other_layer = RadExperts(provider, "blk.12.", template)
    with torch.no_grad():
        torch.testing.assert_close(other_layer(x, choices, weights), expected)
    assert len(set(provider.calls)) == 2  # One reused projection pair, across layer visits.
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b)
