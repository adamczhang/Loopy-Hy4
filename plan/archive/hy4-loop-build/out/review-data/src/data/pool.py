"""Read pinned training sources and build an attributed prompt pool."""
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from .io import atomic_file, read_rows, write_rows

SPLITS = ("train", "heldout", "probe")


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str
    split: str
    columns: tuple[str, ...]
    files: tuple[tuple[str, int], ...]

    @property
    def card(self):
        return f"https://huggingface.co/datasets/{self.repo}/blob/{self.revision}/README.md"


SOURCES = {
    "math": (Source(
        "nvidia/OpenMathInstruct-2", "469216e3f46f4dacf476b382e192485ea51a143e",
        "CC-BY-4.0", "train_1M", ("problem", "expected_answer", "problem_source"),
        (("data/train_1M-00000-of-00003.parquet", 212_931_526),),
    ),),
    "code": (Source(
        "BAAI/TACO", "d593ed0a2becbbc952230bb89be09189bf1056dc",
        "Apache-2.0; upstream MIT and CC-BY-4.0 per card", "train",
        ("question", "input_output", "starter_code", "source", "url", "picture_num"),
        (("ALL/train-00002-of-00009.parquet", 177_530_416),
         ("ALL/train-00003-of-00009.parquet", 179_463_335)),
    ), Source(
        "codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1",
        "MIT", "train", ("problem_id", "question", "input_output", "starter_code", "url"),
        (("train.jsonl", 107_101_272),),
    )),
    "science": (Source(
        "allenai/qasc", "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070",
        "CC-BY-4.0", "train", ("id", "question", "choices", "answerKey"),
        (("data/train-00000-of-00001.parquet", 1_967_904),),
    ),),
    "chat": (Source(
        "HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
        "MIT", "train_sft", ("messages",),
        (("data/train_sft-00000-of-00003-a3ecf92756993583.parquet", 243_999_189),),
    ),),
}
QUOTAS = {
    "pilot": dict(math=8_000, code=1_500, science=5_000, chat=2_000),
    "full": dict(math=35_000, code=1_800, science=7_500, chat=9_500),
}


def source_path(cache, bucket, relative):
    return cache / bucket / Path(relative).name


def fetch_sources(cache):
    files = [(bucket, source, relative, size) for bucket, sources in SOURCES.items()
             for source in sources for relative, size in source.files]
    total = sum(size for _, _, _, size in files)
    if total >= 1_000_000_000:
        raise ValueError("Pinned datasets exceed the download budget")
    for bucket, source, relative, size in files:
        target = source_path(cache, bucket, relative)
        if target.is_file() and target.stat().st_size == size:
            continue
        url = f"https://huggingface.co/datasets/{source.repo}/resolve/{source.revision}/{relative}"
        with urlopen(url, timeout=60) as response, atomic_file(target, "wb") as out:
            shutil.copyfileobj(_BoundedReader(response, size), out, length=1024 * 1024)
            if out.tell() != size:
                raise OSError(f"Unexpected download size for {relative}")


class _BoundedReader:
    def __init__(self, response, size):
        self.response = response
        self.remaining = size

    def read(self, size):
        chunk = self.response.read(min(size, self.remaining + 1))
        self.remaining -= len(chunk)
        if self.remaining < 0:
            raise OSError("Download exceeded its pinned size")
        return chunk


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def grams(text):
    words = re.findall(r"\w+", normalized(text))
    return {
        hashlib.blake2b(" ".join(words[index:index + 13]).encode(), digest_size=8).digest()
        for index in range(len(words) - 12)
    }


def normalize_cases(row):
    if row.get("starter_code") or row.get("picture_num") not in (None, 0, "0", ""):
        return None
    block = row["input_output"]
    try:
        tests = json.loads(block) if isinstance(block, str) else block
    except json.JSONDecodeError:
        return None
    if not isinstance(tests, dict) or tests.get("fn_name"):
        return None
    inputs, outputs = tests.get("inputs"), tests.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return None
    if not 0 < len(inputs) == len(outputs) <= 30:
        return None
    if not all(isinstance(item, str) for item in inputs + outputs):
        return None
    if sum(len(item.encode()) for item in inputs + outputs) > 128_000:
        return None
    return list(zip(inputs, outputs, strict=True))


def normalize_source(bucket, row):
    if bucket == "math":
        answer = row["expected_answer"]
        if isinstance(answer, str) and answer.strip():
            return row["problem"], "End with a line in the form Final answer: <answer>.", {
                "kind": "math", "answer": answer,
            }
    elif bucket == "code":
        cases = normalize_cases(row)
        if cases:
            return row["question"], (
                "Return a single fenced Python program that reads stdin and writes stdout."
            ), {"kind": "code", "cases": cases}
    elif bucket == "science":
        choices = row["choices"]
        if isinstance(choices, list):
            pairs = [(choice["label"], choice["text"]) for choice in choices]
        else:
            pairs = list(zip(choices["label"], choices["text"], strict=True))
        if row["answerKey"] in {label for label, _ in pairs}:
            return row["question"], (
                "\n".join(f"{label}. {choice}" for label, choice in pairs)
                + "\nEnd with a line in the form Final answer: <letter>."
            ), {"kind": "mc", "answer": row["answerKey"]}
    elif bucket == "chat":
        messages = row["messages"]
        if messages and messages[0]["role"] == "user":
            return messages[0]["content"], "", {"kind": "retention"}
    return None


def source_rows(path, columns):
    if path.suffix == ".jsonl":
        for row in read_rows(path):
            yield {column: row.get(column) for column in columns}
        return

    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=256, columns=list(columns), use_threads=False):
        yield from batch.to_pylist()


def candidate_rows(cache, bucket):
    for source in SOURCES[bucket]:
        for relative, _ in source.files:
            path = source_path(cache, bucket, relative)
            for index, block in enumerate(source_rows(path, source.columns)):
                result = normalize_source(bucket, block)
                if result is None:
                    continue
                original, suffix, check = result
                if not isinstance(original, str) or not 0 < len(original.strip()) <= 6_000:
                    continue
                prompt_id = digest(normalized(original))
                text = "\n\n".join(part for part in (original.strip(), suffix) if part)
                origin = {"repo": source.repo, "revision": source.revision, "split": source.split,
                          "file": relative, "row": index, "license": source.license}
                origin.update({key: block[key] for key in ("problem_source", "source", "url", "id", "problem_id")
                               if key in block})
                yield prompt_id, original, text, check, origin


def locator(origin):
    return origin["repo"], origin["file"], origin["row"]


def split_for(prompt_id):
    slot = int(prompt_id[:8], 16) % 1000
    if slot < 40:
        return "heldout"
    if slot < 50:
        return "probe"
    return "train"


def build_pool(cache, profile, blocklists, output):
    blocked_ids, blocked_grams = set(), set()
    for path in blocklists:
        has_prompts = False
        for row in read_rows(path):
            text = row.get("prompt")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}: missing evaluation prompt text")
            has_prompts = True
            blocked_ids.add(digest(normalized(text)))
            blocked_grams.update(grams(text))
        if not has_prompts:
            raise ValueError(f"{path}: evaluation blocklist is empty")
    if not blocked_ids:
        raise ValueError("Provide nonempty JSONL evaluation and BetterBench prompt blocklists")

    # Keep only a lightweight row locator for sorting, then project the selected
    # rows in a second scan. Code checks may contain large stdin/stdout fixtures.
    selected = {}
    for bucket in SOURCES:
        eligible = {}
        for prompt_id, _, _, _, origin in candidate_rows(cache, bucket):
            if prompt_id not in blocked_ids:
                eligible.setdefault(prompt_id, locator(origin))
        chosen = sorted(eligible)[:QUOTAS[profile][bucket]]
        selected[bucket] = {eligible[prompt_id] for prompt_id in chosen}

    candidates = []
    seen = set(blocked_ids)
    for bucket in SOURCES:
        remaining = selected[bucket].copy()
        for prompt_id, original, text, check, origin in candidate_rows(cache, bucket):
            row_locator = locator(origin)
            if row_locator not in remaining:
                continue
            remaining.remove(row_locator)
            if prompt_id not in seen and not (grams(original) & blocked_grams):
                seen.add(prompt_id)
                candidates.append((original, {
                    "id": prompt_id, "bucket": bucket, "split": split_for(prompt_id),
                    "think": int(prompt_id[8:16], 16) % 10 != 0,
                    "messages": [{"role": "user", "content": text}], "check": check,
                    "source": origin,
                }))
            if not remaining:
                break

    reserved = blocked_grams.copy()
    emitted = []
    for split in ("probe", "heldout", "train"):
        split_grams = set()
        for original, row in candidates:
            if row["split"] != split:
                continue
            overlap = grams(original)
            if overlap & reserved:
                continue
            emitted.append(row)
            if split != "train":
                split_grams.update(overlap)
        reserved.update(split_grams)

    counts = Counter((row["split"], row["bucket"]) for row in emitted)
    write_rows(output, sorted(emitted, key=lambda row: row["id"]))
    manifest = {
        "profile": profile,
        "counts": {split: {bucket: counts[split, bucket] for bucket in SOURCES} for split in SPLITS},
        "sources": {bucket: [{"card": source.card, "license": source.license, "split": source.split,
                              "files": dict(source.files)} for source in sources]
                    for bucket, sources in SOURCES.items()},
    }
    with atomic_file(output.with_suffix(".manifest.json")) as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    return manifest["counts"]
