"""A disk cache of frozen decoder anchors and token-dependent coda Engram rows."""

import hashlib
import json
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file


class PreludeCache:
    def __init__(
        self, root: Path, *, base: dict, core_start: int, dtype: str, fp8_fnuz: bool, create: bool = False,
    ):
        self.root = root
        spec = {"version": 1, "base": base, "core_start": core_start, "dtype": dtype, "fp8_fnuz": fp8_fnuz}
        manifest = root / "manifest.json"
        if create and not manifest.exists():
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root) as temporary:
                staged = Path(temporary) / manifest.name
                staged.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
                staged.replace(manifest)
        if json.loads(manifest.read_text(encoding="utf-8")) != spec:
            raise ValueError("Prelude cache manifest does not match base, precision or core")

    def _path(self, ids: list[int]) -> Path:
        digest = hashlib.sha256(array("I", ids).tobytes()).hexdigest()
        return self.root / f"{digest}.safetensors"

    def write(self, ids: list[int], anchor, lookups) -> None:
        path = self._path(ids)
        tensors = {"anchor": anchor.detach().cpu().contiguous()}
        tensors.update({f"engram.{i}": t.detach().cpu().contiguous() for i, t in lookups.items()})
        with TemporaryDirectory(dir=self.root) as temporary:
            staged = Path(temporary) / path.name
            save_file(tensors, staged)
            staged.replace(path)

    def contains(self, ids: list[int]) -> bool:
        return self._path(ids).is_file()

    def read(self, ids: list[int], device: torch.device):
        tensors = load_file(self._path(ids), device="cpu")
        anchor = tensors.pop("anchor").to(device)
        lookups = {int(key.removeprefix("engram.")): value.to(device) for key, value in tensors.items()}
        return anchor, lookups
