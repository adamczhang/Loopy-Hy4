"""Read pinned training sources and build an attributed prompt pool."""
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from .jsonl import atomic_file, read_rows, sha256_file, write_rows

SPLITS = ("train", "heldout", "probe")
DIRECT_PERCENT = 50
ORDER_SALT = "hy4-m4-pool-order-v2:"
# Quota selection uses its own salt: selecting and ordering by the same hash puts the scarce bucket at the tail.
SELECT_SALT = "hy4-m4-pool-select-v3:"
PILOT_MIX = {"math": 40, "code": 25, "science": 15, "chat": 20}
IO_HEADING = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*|[-=]{2,}\s*)?(?:\*\*|__)?(?:input(?: format| specification)?|"
    r"output(?: format| specification)?|constraints|(?:sample )?examples?(?: \d+)?)[.:]?(?:\*\*|__)?[.:]?(?:\s*[-=]{2,})?[ \t]*(?:\n|$)"
)
CHOICE_START = re.compile(r"\s+(?:\(?[A-H]\)|[A-H][.:])\s+")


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
        ("question", "input_output", "starter_code", "source", "url", "picture_num", "difficulty"),
        (("ALL/train-00002-of-00009.parquet", 177_530_416),
         ("ALL/train-00003-of-00009.parquet", 179_463_335)),
    ), Source(
        "codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1",
        "MIT", "train", ("problem_id", "question", "input_output", "starter_code", "url", "difficulty"),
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
    "pilot": dict(math=10_000, code=6_000, science=4_000, chat=5_000),
    "full": dict(math=35_000, code=1_025, science=7_500, chat=9_500),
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


def problem_url(url):
    if not url:
        return None
    parsed = urlsplit(url)
    host = parsed.netloc.casefold().removeprefix("www.")
    path = parsed.path.rstrip("/")
    if host == "codeforces.com":
        path = re.sub(r"^/problemset/problem/(\d+)/", r"/contest/\1/problem/", path)
    return host + path if host and path else url


def word_tokens(text):
    return tuple(re.findall(r"\w+", normalized(text)))


def overlap_text(text, bucket):
    if bucket == "code":
        stem = IO_HEADING.split(text, maxsplit=1)[0].strip()
        if len(word_tokens(stem)) >= 5:
            return stem
    return text


def grams(words, size):
    return {
        hashlib.blake2b(" ".join(words[index:index + size]).encode(), digest_size=8).digest()
        for index in range(len(words) - size + 1)
    }


def variants(words):
    yield words
    if len(words) >= 5:
        for index in range(len(words)):
            yield words[:index] + words[index + 1:]


class Exclusions:
    def __init__(self):
        self.exact = set()
        self.long = set()
        self.short = set()
        self.windows = set()
        self.short_windows = set()

    def add(self, text, bucket=None):
        self.exact.add(digest(normalized(text)))
        text = overlap_text(text, bucket)
        words = word_tokens(text)
        self.long.update(grams(words, 13))
        self.windows.update(grams(words, 8))
        stem = word_tokens(CHOICE_START.split(text, maxsplit=1)[0])
        if 0 < len(stem) < 13:
            self.short.update(variants(stem))
            self.short_windows.update(grams(stem, 8))

    def overlaps(self, prompt_id, words):
        if prompt_id in self.exact or grams(words, 13) & self.long:
            return True
        if 0 < len(words) < 13:
            return bool(grams(words, 8) & self.windows or any(
                variant in self.short for variant in variants(words)
            ))
        return bool(self.short_windows and grams(words, 8) & self.short_windows)


def difficulty_for(bucket, origin):
    if bucket == "math":
        source = (origin.get("problem_source") or "").casefold()
        if "gsm8k" in source:
            return "math_gsm8k_style"
        if "math" in source:
            return "math_competition_style"
        return "math_unrated"
    if bucket == "code":
        label = origin.get("difficulty") or "unrated"
        return "code_" + "_".join(word_tokens(str(label)))
    return bucket + "_unrated"


def code_cases(row):
    if row.get("starter_code") or row.get("picture_num") not in (None, 0, "0", "", "None"):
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
    if not 0 < len(inputs) == len(outputs):
        return None
    if not all(isinstance(item, str) for item in inputs + outputs):
        return None
    if len(set(inputs)) < 2:
        return None
    return list(zip(inputs, outputs, strict=True))


def sample_cases(cases, minimum, byte_limit):
    unique = {stdin: stdout for stdin, stdout in cases
              if 0 < len(stdin.encode()) <= byte_limit and len(stdout.encode()) <= byte_limit}
    if len(unique) < minimum:
        return []
    ordered = sorted(unique.items(), key=lambda case: (len(case[0]), digest(case[0])))
    count = min(len(ordered), 8)
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def normalize_cases(row):
    cases = code_cases(row)
    if not cases:
        return None
    if len(cases) <= 30 and sum(len(item.encode()) for case in cases for item in case) <= 128_000:
        return cases
    return sample_cases(cases, 4, 8_000)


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
                "Return a single fenced Python program that reads stdin and writes stdout. Use no threads."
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
                origin.update({key: block[key] for key in ("problem_source", "source", "url", "id", "problem_id", "difficulty")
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


def pool_order_key(row):
    return digest(ORDER_SALT + row["id"])


def balance_pilot(rows, blocked_counts):
    counts = Counter(row["bucket"] for row in rows if row["split"] == "train")
    if any(counts[bucket] == 0 for bucket in PILOT_MIX):
        raise ValueError("Balanced pilot requires candidates in every bucket")
    total = min(counts[bucket] * 100 // share for bucket, share in PILOT_MIX.items())
    quotas = {bucket: total * share // 100 for bucket, share in PILOT_MIX.items()}
    emitted = []
    for row in sorted(rows, key=lambda row: digest(SELECT_SALT + row["id"])):
        bucket = row["bucket"]
        if row["split"] == "train":
            if quotas[bucket] == 0:
                blocked_counts[bucket, "mix_reserve"] += 1
                continue
            quotas[bucket] -= 1
        emitted.append(row)
    return emitted


def order_pool(rows):
    """Mix sources by salted hash and alternate mode within each stratum."""
    rows.sort(key=pool_order_key)
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["bucket"], row["source"]["repo"], row["difficulty"]].append(row)
    split_modes = Counter()
    for (split, _, _, _), group in sorted(groups.items()):
        first_think = split_modes[split, "direct"] > split_modes[split, "think"]
        for index, row in enumerate(group):
            row["think"] = (index % 2 == 0) == first_think
            split_modes[split, "think" if row["think"] else "direct"] += 1
    return split_modes


def build_pool(cache, profile, blocklists, output, *, codec=None, max_prefix_tokens=None, balance=False):
    blocked = Exclusions()
    code_blocked = Exclusions()
    blocked_urls = set()
    blocked_counts = Counter()
    for path in blocklists:
        has_prompts = False
        for row in read_rows(path):
            text = row.get("stem") or row.get("prompt") or "\n\n".join(
                message["content"] for message in row.get("messages", [])
            )
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}: missing evaluation prompt text")
            has_prompts = True
            bucket = row.get("bucket") or row.get("kind") or row.get("category")
            blocked.add(text, bucket)
            code_blocked.add(text, "code")
            url = row.get("source") if isinstance(row.get("source"), dict) else {}
            if url.get("url"):
                blocked_urls.add(problem_url(url["url"]))
            full = row.get("prompt")
            if isinstance(full, str) and full.strip() and full != text:
                blocked.add(full, bucket)
                code_blocked.add(full, "code")
        if not has_prompts:
            raise ValueError(f"{path}: evaluation blocklist is empty")
    if not blocked.exact:
        raise ValueError("Provide nonempty JSONL evaluation and BetterBench prompt blocklists")

    # Keep only a lightweight row locator for sorting, then project the selected
    # rows in a second scan. Code checks may contain large stdin/stdout fixtures.
    selected = {}
    for bucket in SOURCES:
        eligible = {}
        for prompt_id, _, _, _, origin in candidate_rows(cache, bucket):
            if prompt_id not in blocked.exact:
                eligible.setdefault(prompt_id, locator(origin))
        chosen = sorted(eligible)[:QUOTAS[profile][bucket]]
        selected[bucket] = {eligible[prompt_id] for prompt_id in chosen}

    candidates = []
    seen = set()
    seen_urls = set()
    for bucket in SOURCES:
        remaining = selected[bucket].copy()
        for prompt_id, original, text, check, origin in candidate_rows(cache, bucket):
            row_locator = locator(origin)
            if row_locator not in remaining:
                continue
            remaining.remove(row_locator)
            words = word_tokens(overlap_text(original, bucket))
            exclusions = code_blocked if bucket == "code" else blocked
            url = problem_url(origin.get("url"))
            if exclusions.overlaps(prompt_id, words) or url in blocked_urls:
                blocked_counts[bucket, "evaluation_overlap"] += 1
            elif prompt_id not in seen and url not in seen_urls:
                messages = [{"role": "user", "content": text}]
                if codec and (codec.has_controls(text) or any(
                        len(codec.encode(codec.render({"messages": messages, "think": think}, True)))
                        > max_prefix_tokens for think in (True, False))):
                    blocked_counts[bucket, "tokenizer_ineligible"] += 1
                    continue
                seen.add(prompt_id)
                if url:
                    seen_urls.add(url)
                candidates.append((original, {
                    "id": prompt_id, "bucket": bucket, "split": split_for(prompt_id),
                    "difficulty": difficulty_for(bucket, origin),
                    "messages": messages, "check": check,
                    "source": origin,
                }))
            if not remaining:
                break

    reserved = Exclusions()
    emitted = []
    short_counts = Counter()
    for split in ("probe", "heldout", "train"):
        accepted = []
        for original, row in candidates:
            if row["split"] != split:
                continue
            words = word_tokens(overlap_text(original, row["bucket"]))
            if reserved.overlaps(row["id"], words):
                blocked_counts[row["bucket"], "cross_split_overlap"] += 1
                continue
            emitted.append(row)
            short_counts[split] += int(len(words) < 13)
            if split != "train":
                accepted.append((original, row["bucket"]))
        for original, bucket in accepted:
            reserved.add(original, bucket)

    if balance:
        emitted = balance_pilot(emitted, blocked_counts)
    split_modes = order_pool(emitted)
    counts = Counter((row["split"], row["bucket"]) for row in emitted)
    write_rows(output, emitted)
    manifest = {
        "profile": profile,
        "order_salt": ORDER_SALT,
        "select_salt": SELECT_SALT,
        "target_bucket_percent": PILOT_MIX if balance else None,
        "requested_by_bucket": QUOTAS[profile],
        "direct_target_percent": DIRECT_PERCENT,
        "reasoning_modes_by_split": {split: {mode: split_modes[split, mode] for mode in ("direct", "think")}
                                     for split in SPLITS},
        "tokenizer": codec.fingerprint if codec else None,
        "max_prefix_tokens": max_prefix_tokens if codec else None,
        "pool_sha256": sha256_file(output),
        "exclude_sha256": {str(path): sha256_file(path) for path in blocklists},
        "short_prompts_by_split": dict(short_counts),
        "excluded_selected_by_bucket": {
            bucket: {reason: count for (name, reason), count in blocked_counts.items() if name == bucket}
            for bucket in SOURCES
        },
        "counts": {split: {bucket: counts[split, bucket] for bucket in SOURCES} for split in SPLITS},
        "sources": {bucket: [{"card": source.card, "license": source.license, "split": source.split,
                              "files": dict(source.files)} for source in sources]
                    for bucket, sources in SOURCES.items()},
    }
    with atomic_file(output.with_suffix(".manifest.json")) as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    return manifest["counts"]
