"""Read and validate the data pipeline's shard manifest before training."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple


def _think_mask(row: dict, ids: list[int], marker_ids: tuple[int, int] | None) -> list[bool] | None:
    # The token at the opening marker predicts the first reasoning token. The
    # token immediately before the closing marker predicts the end of thinking.
    prompt_len = row["prompt_len"]
    first_predictor = max(0, prompt_len - 1)
    explicit = row.get("think_mask")
    if explicit is not None:
        if (
            not isinstance(explicit, list) or len(explicit) != len(row["ids"])
            or any(x not in (0, 1) for x in explicit)
            or any(explicit[:first_predictor]) or any(explicit[len(ids):])
            or (row.get("think") is False and any(explicit))
        ):
            raise ValueError("think_mask must mark only token-aligned assistant reasoning positions")
        return explicit[:len(ids)]
    if row.get("think") is not True or marker_ids is None:
        return None
    begin, end = marker_ids
    try:
        start = ids.index(begin, first_predictor)
        stop = ids.index(end, start + 1)
    except ValueError:
        return None
    return [start <= index < stop for index in range(len(ids))]


class TrainingRow(NamedTuple):
    ids: list[int]
    loss_mask: list[int]
    think_mask: list[bool] | None
    prompt_len: int


@dataclass(frozen=True)
class Shard:
    path: Path
    rows: int
    active_tokens: int


@dataclass(frozen=True)
class TrainingData:
    shards: tuple[Shard, ...]
    width: int
    pad_id: int
    stop_id: int
    marker_ids: tuple[int, int] | None

    @classmethod
    def open(
        cls, path: Path, *, tokenizer_dir: Path, seq_len: int,
        stop_ids: tuple[int, ...], marker_ids=None, tokenizer_sha256: dict[str, str] | None = None,
    ):
        if path.is_dir():
            path = path / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("format") != "loop-distill-jsonl-v1":
            raise ValueError(f"{path}: expected a loop-distill-jsonl-v1 manifest")
        width = manifest["sequence_length"]
        if type(width) is not int or not 2 <= width <= seq_len:
            raise ValueError("Manifest sequence_length exceeds the trainer context or is invalid")
        pad, stop = manifest["pad_id"], manifest["stop_id"]
        if any(type(i) is not int or i < 0 for i in (pad, stop)) or stop_ids and stop not in stop_ids:
            raise ValueError("Manifest pad_id or stop_id is invalid for this run")

        files = manifest["tokenizer"]
        if not isinstance(files, dict) or not files:
            raise ValueError("Manifest must enumerate tokenizer file fingerprints")
        if tokenizer_sha256 is not None and any(files.get(name) != digest for name, digest in tokenizer_sha256.items()):
            raise ValueError("Dataset tokenizer fingerprints do not match the run config")
        actual = {}
        for name, digest in files.items():
            if Path(name).name != name or name in {"", ".", ".."}:
                raise ValueError("Tokenizer manifest keys must be filenames")
            with (tokenizer_dir / name).open("rb") as file:
                actual[name] = hashlib.file_digest(file, "sha256").hexdigest()
            if actual[name] != digest:
                raise ValueError(f"Tokenizer fingerprint mismatch: {name}")
        fingerprint = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
        if fingerprint != manifest["tokenizer_fingerprint"]:
            raise ValueError("Tokenizer fingerprint mismatch: aggregate")

        declared = manifest.get("think_token_ids")
        if declared is not None and marker_ids is not None and tuple(declared) != tuple(marker_ids):
            raise ValueError("Manifest think_token_ids do not match the run config")
        markers = declared if declared is not None else marker_ids
        if markers is not None and (
            len(markers) != 2 or any(type(i) is not int or i < 0 for i in markers) or markers[0] == markers[1]
        ):
            raise ValueError("think_token_ids must contain distinct opening and closing IDs")

        root = path.parent.resolve()
        shards = []
        seen = set()
        for entry in manifest["shards"]:
            relative = Path(entry["path"])
            resolved = (root / relative).resolve()
            if relative.is_absolute() or not resolved.is_relative_to(root) or resolved in seen:
                raise ValueError(f"Invalid or duplicate shard path: {entry['path']}")
            seen.add(resolved)
            if entry["split"] != "train":
                continue
            rows, tokens = entry["rows"], entry["active_tokens"]
            if type(rows) is not int or type(tokens) is not int or rows <= 0 or not 2 * rows <= tokens <= width * rows:
                raise ValueError(f"Invalid shard counts: {entry['path']}")
            shards.append(Shard(resolved, rows, tokens))
        if not shards or sum(shard.rows for shard in shards) != manifest["counts"].get("train"):
            raise ValueError("Manifest training shard counts do not match its train total")
        data = cls(tuple(shards), width, pad, stop, tuple(markers) if markers is not None else None)
        # Validate all training files and counts before constructing a real model.
        for _ in data.rows():
            pass
        return data

    def rows(self, *, vocab_size: int | None = None, repeat: bool = False):
        while True:
            for shard in self.shards:
                count = tokens = 0
                with shard.path.open(encoding="utf-8") as source:
                    for number, line in enumerate(source, 1):
                        try:
                            row = self._row(json.loads(line), vocab_size)
                        except (ValueError, KeyError, TypeError) as error:
                            raise ValueError(f"{shard.path}:{number}: {error}") from error
                        count += 1
                        tokens += len(row.ids)
                        yield row
                if (count, tokens) != (shard.rows, shard.active_tokens):
                    raise ValueError(f"{shard.path}: actual row or token count does not match the manifest")
            if not repeat:
                return

    def _row(self, row: dict, vocab_size: int | None) -> TrainingRow:
        length, prompt_len = row["length"], row["prompt_len"]
        ids, mask = row["ids"], row["loss_mask"]
        if not (
            type(length) is int and type(prompt_len) is int and 0 <= prompt_len < length
            and 2 <= length <= self.width == len(ids) == len(mask)
            and row["teacher_span"] == [prompt_len, length] and row["split"] == "train"
        ):
            raise ValueError("Invalid length, teacher span, array width or split")
        if ids[length - 1] != self.stop_id or ids[length:] != [self.pad_id] * (self.width - length):
            raise ValueError("Shard row must end with the declared stop ID and use the declared padding")
        ids = ids[:length]
        if any(type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size) for i in ids):
            raise ValueError("Token ID outside model vocabulary")
        if mask != [0] * self.width and mask != [0] * prompt_len + [1] * (length - prompt_len) + [0] * (self.width - length):
            raise ValueError("CE mask must cover the answer span or be all zero")
        return TrainingRow(ids, mask[:length], _think_mask(row, ids, self.marker_ids), prompt_len)
