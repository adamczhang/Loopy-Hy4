"""Streaming JSONL and atomic publication."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager


def json_line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


@contextmanager
def atomic_file(path, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"encoding": "utf-8"} if mode == "w" else {}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as file:
        temp = file.name
        try:
            yield file
            file.close()
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)


def write_rows(path, rows):
    with atomic_file(path) as file:
        for row in rows:
            file.write(json_line(row) + "\n")


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
