import hashlib
import json

import pytest


@pytest.fixture
def make_manifest(tmp_path):
    def write(tokenizer_dir, documents, *, width=12, stop_id=2, pad_id=0):
        tokenizer = tokenizer_dir / "tokenizer.json"
        tokenizer.write_text("{}")
        fingerprint = {tokenizer.name: hashlib.sha256(tokenizer.read_bytes()).hexdigest()}
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        manifest = dataset / "manifest.json"
        shards = []
        # Each row gets its own shard to exercise ordering across shard boundaries.
        for index, row in enumerate(documents):
            length = row["length"]
            name = f"train-{index:05d}.jsonl"
            padded = {
                **row, "split": "train",
                "ids": row["ids"] + [pad_id] * (width - length),
                "loss_mask": row["loss_mask"] + [0] * (width - length),
            }
            (dataset / name).write_text(json.dumps(padded) + "\n")
            shards.append({"path": name, "split": "train", "rows": 1, "active_tokens": length})
        manifest.write_text(json.dumps({
            "format": "loop-distill-jsonl-v1", "sequence_length": width, "pad_id": pad_id, "stop_id": stop_id,
            "tokenizer": fingerprint,
            "tokenizer_fingerprint": hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest(),
            "counts": {"train": len(shards)}, "shards": shards,
        }))
        return manifest
    return write
