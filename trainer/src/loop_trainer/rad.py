"""Read-only Radiance RAD2 container access (stock Radiance v2.4.1 abi/rad_{format,encoding}.h)."""

import fcntl
import hashlib
import json
import mmap
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np


_HEADER = struct.Struct("<II30Q")
_ENTRY = struct.Struct("<3Q2I6q3iI5Q")
_PLANE = struct.Struct("<2Q")
_ENCODING = struct.Struct("<24s24si4x")
_ENCODING_PLANE = struct.Struct("<24s2I4q")
_ENCODING_BYTES = _ENCODING.size + 8 * _ENCODING_PLANE.size
_KV = struct.Struct("<QI4x8s")

F32, F16, BF16, E4M3 = 1, 2, 3, 4
I8, I32, I64, U32, U5 = 8, 11, 12, 13, 26
_STORAGE = {
    F32: "<f4", F16: "<f2", BF16: "<u2", E4M3: "u1",
    I8: "i1", I32: "<i4", I64: "<i8", U32: "<u4", U5: "u1",
}


@dataclass(frozen=True)
class PlaneEncoding:
    role: str
    dtype: int
    kind: int
    block: tuple[int, int]
    extent: tuple[int, int]


@dataclass(frozen=True)
class Encoding:
    scheme: str
    transform: str
    planes: tuple[PlaneEncoding, ...]


@dataclass(frozen=True)
class Plane:
    offset: int
    size: int
    encoding: PlaneEncoding


@dataclass(frozen=True)
class RadTensor:
    name: str
    shape: tuple[int, ...]
    format_id: int
    offset: int
    size: int
    encoding: Encoding
    planes: dict[str, Plane]


def project_verification_dir() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for root in (start, *start.parents):
            if (root / "trainer" / "pyproject.toml").is_file():
                return root / "state" / "rad-verified"
    raise ValueError("Cannot find the trainer project for the RAD verification marker")


def _verification_record(file: BinaryIO, path: Path, digest: str, revision: str | None) -> dict:
    stat = os.fstat(file.fileno())
    return {
        "path": str(path), "sha256": digest, "revision": revision, "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
        "device": stat.st_dev, "inode": stat.st_ino,
    }


def _verify(file: BinaryIO, path: Path, digest: str, revision: str | None,
            directory: Path | None, force: bool) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Expected a 64-digit RAD SHA-256")
    digest = digest.lower()

    def check(expected: dict) -> None:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"RAD SHA-256 mismatch for {path}")
        if _verification_record(file, path, digest, revision) != expected:
            raise ValueError(f"RAD file changed during SHA-256 verification: {path}")

    if directory is None:
        check(_verification_record(file, path, digest, revision))
        return
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(path)).hexdigest()
    marker = directory / (key + ".json")
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = _verification_record(file, path, digest, revision)
        if not force:
            try:
                if json.loads(marker.read_text(encoding="utf-8")) == expected:
                    return
            except (FileNotFoundError, ValueError):
                pass
        check(expected)
        with TemporaryDirectory(dir=directory) as tmpdir:
            staged = Path(tmpdir) / marker.name
            staged.write_text(json.dumps(expected) + "\n", encoding="utf-8")
            staged.replace(marker)


class RadFile:
    def __init__(
        self, path: Path, *, expected_sha256: str | None = None, revision: str | None = None,
        verification_dir: Path | None = None, force_recheck: bool = False,
    ):
        self.path = Path(path).resolve()
        with self.path.open("rb") as file:
            if expected_sha256 is not None:
                _verify(file, self.path, expected_sha256, revision, verification_dir, force_recheck)
            self._mmap = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._read_tables()
        except BaseException:
            self._mmap.close()
            raise

    def _read_tables(self) -> None:
        mapped = self._mmap
        if len(mapped) < _HEADER.size:
            raise ValueError("Truncated RAD header")
        magic, version, size, arch, model, quant, recipe, created_by, *sections = _HEADER.unpack_from(mapped)
        if (magic, version, size) != (0x31444152, 2, len(mapped)):
            raise ValueError("Invalid RAD2 magic, version or file size")
        (strings, str_bytes, meta, meta_count, directory, tensor_count, planes, plane_count,
         encodings, enc_count, _, _, _, _, data, data_bytes, *_) = sections
        for start, count, stride in (
            (strings, str_bytes, 1), (meta, meta_count, _KV.size),
            (directory, tensor_count, _ENTRY.size), (planes, plane_count, _PLANE.size),
            (encodings, enc_count, _ENCODING_BYTES), (data, data_bytes, 1),
        ):
            if start > size or count * stride > size - start:
                raise ValueError("RAD section outside file")

        def string(offset: int) -> str:
            if offset >= str_bytes:
                raise ValueError("RAD string offset outside string table")
            start = strings + offset
            end = mapped.find(b"\0", start, strings + str_bytes)
            if end < 0:
                raise ValueError("Unterminated RAD string")
            return mapped[start:end].decode("utf-8")

        self.version = version
        self.file_bytes = size
        self.arch = string(arch)
        self.model = string(model)
        self.source_quant = string(quant)
        self.recipe = string(recipe)
        self.created_by = string(created_by)
        self.metadata = {}
        for i in range(meta_count):
            key, kind, value = _KV.unpack_from(mapped, meta + i * _KV.size)
            if kind == 1:
                value = struct.unpack("<q", value)[0]
            elif kind == 2:
                value = string(struct.unpack("<Q", value)[0])
            elif kind == 100:
                value = struct.unpack("<d", value)[0]
            else:
                raise ValueError(f"Unknown RAD metadata type {kind}")
            self.metadata[string(key)] = value

        encs = []
        for i in range(enc_count):
            start = encodings + i * _ENCODING_BYTES
            scheme, transform, count = _ENCODING.unpack_from(mapped, start)
            if not 1 <= count <= 8:
                raise ValueError("Invalid RAD encoding plane count")
            definitions = []
            for p in range(count):
                pos = start + _ENCODING.size + p * _ENCODING_PLANE.size
                role, dtype, kind, br, bc, er, ec = _ENCODING_PLANE.unpack_from(mapped, pos)
                definitions.append(PlaneEncoding(_cstring(role), dtype, kind, (br, bc), (er, ec)))
            encs.append(Encoding(_cstring(scheme), _cstring(transform), tuple(definitions)))
        self.encodings = tuple(encs)
        self._encoding_offset = encodings

        self.tensors: dict[str, RadTensor] = {}
        for i in range(tensor_count):
            entry = _ENTRY.unpack_from(mapped, directory + i * _ENTRY.size)
            name = string(entry[0])
            format_id, rank = entry[3:5]
            shape = entry[5:5 + rank]
            count, first, offset, length = entry[14:18]
            if (format_id >= len(encs) or not 1 <= rank <= 6 or min(shape) <= 0
                    or first + count > plane_count or not data <= offset <= offset + length <= data + data_bytes):
                raise ValueError(f"Invalid RAD tensor entry {name}")
            encoding = encs[format_id]
            if count != len(encoding.planes) or name in self.tensors:
                raise ValueError(f"Invalid RAD directory for {name}")
            locations = {}
            for p, definition in enumerate(encoding.planes):
                pos, length_p = _PLANE.unpack_from(mapped, planes + (first + p) * _PLANE.size)
                if (not offset <= pos <= pos + length_p <= offset + length
                        or definition.role in locations):
                    raise ValueError(f"Invalid RAD plane {name}/{definition.role}")
                locations[definition.role] = Plane(pos, length_p, definition)
            self.tensors[name] = RadTensor(name, shape, format_id, offset, length, encoding, locations)

    def encoding_record(self, format_id: int) -> bytes:
        """Read the original ABI descriptor for a tensor's format ID."""
        if not 0 <= format_id < len(self.encodings):
            raise IndexError(format_id)
        offset = self._encoding_offset + format_id * _ENCODING_BYTES
        return self._mmap[offset:offset + _ENCODING_BYTES]

    def plane_array(self, tensor: RadTensor, role: str) -> np.ndarray:
        """Return a read-only, zero-copy plane view. Release it before closing the file."""
        plane = tensor.planes[role]
        dtype = np.dtype(_STORAGE[plane.encoding.dtype])
        if plane.size % dtype.itemsize:
            raise ValueError(f"Misaligned RAD plane {tensor.name}/{role}")
        return np.frombuffer(self._mmap, dtype=dtype, count=plane.size // dtype.itemsize, offset=plane.offset)

    def close(self) -> None:
        self._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _cstring(value: bytes) -> str:
    return value.split(b"\0", 1)[0].decode("ascii")
