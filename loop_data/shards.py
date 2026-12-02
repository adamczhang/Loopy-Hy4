"""Render model-native chats and publish fixed-length trainer shards."""
import ast
import base64
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from .audit import Attrition
from .collect import make_payload, post_json
from .jsonl import json_line, read_rows, sha256_file
from .pool import SPLITS

SEQUENCE_LENGTH = 2048


def moonlight_encoder(directory, config):
    import tiktoken

    # Only parse the upstream literal regex. Moonlight ships Python tokenizer
    # code alongside its BPE ranks; nothing from the model repo is executed.
    source = ast.parse((directory / "tokenization_moonshot.py").read_text(encoding="utf-8"))
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef)
               and node.name == "TikTokenTokenizer")
    pattern = next(node.value for node in cls.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "pat_str"
                           for target in node.targets))
    if (not isinstance(pattern, ast.Call) or not isinstance(pattern.func, ast.Attribute)
            or pattern.func.attr != "join" or len(pattern.args) != 1 or pattern.keywords):
        raise ValueError("Unexpected Moonlight tokenizer pattern")
    regex = ast.literal_eval(pattern.func.value).join(ast.literal_eval(pattern.args[0]))
    with (directory / "tiktoken.model").open("rb") as vocab:
        ranks = {base64.b64decode(token, validate=True): int(rank)
                 for token, rank in (line.split() for line in vocab if line.strip())}
    specials = {
        int(index): token["content"] for index, token in config["added_tokens_decoder"].items()
    }
    specials = {
        specials.get(index, f"<|reserved_token_{index}|>"): index
        for index in range(len(ranks), len(ranks) + 258)
    }
    return tiktoken.Encoding("moonlight", pat_str=regex, mergeable_ranks=ranks, special_tokens=specials), specials


def template_error(message):
    raise ValueError(message)


class Codec:
    def __init__(self, profile, directory):
        self.profile = profile
        config_path = directory / "tokenizer_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        template_path = directory / "chat_template.jinja"
        files = [config_path]
        if template_path.exists():
            files.append(template_path)
            template = template_path.read_text(encoding="utf-8")
        else:
            template = config["chat_template"]
        env = ImmutableSandboxedEnvironment(trim_blocks=True,
                                             lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = template_error
        self.template = env.from_string(template)
        self.config = config
        self.think_token_ids = None
        eos = config["eos_token"]
        self.stop = "<|im_end|>" if profile == "moonlight" else eos
        if profile == "moonlight":
            encoder, specials = moonlight_encoder(directory, config)
            self.specials = specials
            self.vocab_size = encoder.n_vocab
            self.encode = lambda text: encoder.encode(text, allowed_special="all")
            files.extend((directory / "tiktoken.model", directory / "tokenization_moonshot.py"))
        else:
            from tokenizers import Tokenizer

            vocab_path = directory / "tokenizer.json"
            encoder = Tokenizer.from_file(str(vocab_path))
            self.vocab_size = encoder.get_vocab_size()
            self.specials = {token.content: index for index, token in
                             encoder.get_added_tokens_decoder().items() if token.special}
            if profile == "hy4":
                for marker in ("<think:opensource>", "</think:opensource>"):
                    token_id = encoder.token_to_id(marker)
                    if token_id is not None:
                        self.specials[marker] = token_id
                think_ids = tuple(self.specials.get(marker)
                                  for marker in ("<think:opensource>", "</think:opensource>"))
                if None not in think_ids:
                    self.think_token_ids = think_ids
            self.encode = lambda text: encoder.encode(text, add_special_tokens=False).ids
            files.append(vocab_path)
        self.control_ids = set(self.specials.values())
        stops = self.encode(self.stop)
        pads = self.encode(config.get("pad_token") or eos)
        if len(stops) != 1 or len(pads) != 1:
            raise ValueError("The terminator and pad must each be a single token")
        self.stop_id = stops[0]
        self.pad_id = pads[0]
        self.fingerprint = {file.name: sha256_file(file) for file in files}

    def has_controls(self, text):
        return any(token in self.control_ids for token in self.encode(text))

    def render(self, row, generation):
        messages = row["messages"]
        if not generation:
            messages = [*messages, {"role": "assistant", "content": row["answer"],
                                    "reasoning_content": row["reasoning"]}]
        kwargs = {
            "messages": messages, "add_generation_prompt": generation, "tools": None,
            "bos_token": self.config.get("bos_token"), "eos_token": self.config["eos_token"],
        }
        if self.profile == "hy4":
            kwargs["reasoning_effort"] = "high" if row["think"] else "no_think"
        return self.template.render(**kwargs)

    def make_document(self, row, width):
        fields = [*(message["content"] for message in row["messages"]),
                  row["answer"], row["reasoning"]]
        if any(self.has_controls(text) for text in fields):
            return None, "control_token"
        if self.profile != "hy4" and row["reasoning"]:
            return None, "unexpected_reasoning"

        prefix = self.render(row, generation=True)
        prefix_ids = self.encode(prefix)
        emitted = row.get("completion_token_ids")
        added_stop = False
        measured = row.get("completion_tokens")
        count_delta = None
        if emitted is not None:
            if (not isinstance(emitted, list) or not emitted or any(
                    type(token) is not int or not 0 <= token < self.vocab_size for token in emitted)):
                return None, "invalid_emitted_ids"
            if self.stop_id in emitted[:-1]:
                return None, "unexpected_emitted_stop"
            allowed_controls = {self.stop_id}
            if row["think"] and self.think_token_ids:
                allowed_controls.add(self.think_token_ids[1])
            if (set(emitted) & self.control_ids) - allowed_controls:
                return None, "unexpected_emitted_control"
            if emitted[-1] != self.stop_id and emitted[-1] in self.control_ids:
                return None, "unexpected_emitted_stop"
            added_stop = emitted[-1] != self.stop_id
            response = [*emitted, self.stop_id] if added_stop else emitted
        else:
            full = self.render(row, generation=False)
            if not full.startswith(prefix):
                raise ValueError(f"Chat template changed the generation prefix for {row['id']}")
            # Encode the two sides separately to preserve the teacher's prefix.
            response = self.encode(full[len(prefix):].rstrip())
            if not response or response[-1] != self.stop_id:
                raise ValueError(f"Chat template omitted the turn terminator for {row['id']}")
            if type(measured) is int and measured >= 0:
                count_delta = len(response) - measured
                if abs(count_delta) > 2:
                    return None, "fallback_count_mismatch"
        length = len(prefix_ids) + len(response)
        if length > width:
            return None, "overlength"
        if len(response) < 2:
            return None, "empty_answer"
        n_pad = width - length
        return {
            **{key: row[key] for key in ("id", "split", "bucket", "think")},
            "ids": prefix_ids + response + [self.pad_id] * n_pad,
            "length": length,
            "prompt_len": len(prefix_ids),
            "loss_mask": [0] * len(prefix_ids) + [int(row["verified"])] * len(response) + [0] * n_pad,
            "teacher_span": [len(prefix_ids), length],
            "completion_id_source": "emitted" if emitted is not None else "retokenized",
            "appended_stop_id": added_stop,
            "retokenized_count_delta": count_delta,
        }, "kept"


def write_shards(input_path, output, codec, rows_per_shard, allow_dry_run):
    if output.exists():
        raise ValueError("Choose a fresh output directory for the shards")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    output_counts = Counter()
    audit = Attrition()
    active = Counter()
    seen = set()
    files = []
    file_rows = Counter()
    file_tokens = Counter()
    teacher = None
    shard_names = {}

    with tempfile.TemporaryDirectory(prefix=".shards-", dir=output.parent) as temp:
        directory = Path(temp)
        with ExitStack() as stack:
            shard = {}
            for row in read_rows(input_path):
                run = {key: row[key] for key in ("teacher", "model", "dry_run", "profile", "request", "run_fingerprint")}
                if row["id"] in seen or (teacher is not None and teacher != run):
                    raise ValueError("Shard inputs must have unique IDs from a single teacher run")
                if run["profile"] != codec.profile or (run["dry_run"] and not allow_dry_run):
                    raise ValueError("Shard input does not match the requested profile or dry-run mode")
                seen.add(row["id"])
                teacher = run
                document, reason = codec.make_document(row, SEQUENCE_LENGTH)
                counts[reason] += 1
                audit.add(row, reason, document is not None, row["reasoning"])
                if document is None:
                    continue
                split, bucket = document["split"], document["bucket"]
                if split not in SPLITS:
                    raise ValueError(f"Unknown split {split!r}")
                id_source = document["completion_id_source"]
                output_counts[id_source] += 1
                if id_source == "retokenized":
                    delta = document["retokenized_count_delta"]
                    output_counts["retokenized_missing_count" if delta is None
                                  else "retokenized_count_differs" if delta else "retokenized_count_matches"] += 1
                output_counts["appended_stop_id"] += int(document["appended_stop_id"])
                index, slot = divmod(counts[split], rows_per_shard)
                if slot == 0:
                    if split in shard:
                        shard[split].close()
                    name = f"{split}-{index:05d}.jsonl"
                    files.append(name)
                    shard_names[split] = name
                    shard[split] = stack.enter_context((directory / name).open("x", encoding="utf-8"))
                shard[split].write(json_line(document) + "\n")
                name = shard_names[split]
                file_rows[name] += 1
                file_tokens[name] += document["length"]
                counts[split] += 1
                active[split, bucket] += document["length"]

        manifest = {
            "format": "loop-distill-jsonl-v1", "sequence_length": SEQUENCE_LENGTH,
            "pad_id": codec.pad_id, "stop_id": codec.stop_id,
            "think_token_ids": codec.think_token_ids,
            "tokenizer": codec.fingerprint,
            "tokenizer_fingerprint": hashlib.sha256(
                json.dumps(codec.fingerprint, sort_keys=True).encode()
            ).hexdigest(),
            "teacher": teacher,
            "files": sorted(files),
            "shards": [{"path": name, "split": name.split("-")[0], "rows": file_rows[name],
                        "active_tokens": file_tokens[name]} for name in sorted(files)],
            "counts": dict(counts), "completion_ids": dict(output_counts), "attrition": audit.report(),
            "active_tokens": {split: {bucket: tokens for (name, bucket), tokens in active.items()
                                      if name == split} for split in SPLITS},
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(directory, output)
    return manifest


def radiance_preflight(pool, base_url, model, limit, codec, timeout):
    base = base_url.rstrip("/")
    rows = read_rows(pool)
    checked = 0
    modes = set()
    for row in rows:
        if any(codec.has_controls(message["content"]) for message in row["messages"]):
            continue
        payload = make_payload(row, "hy4", {"model": model, "n": 1, "stream": False}, 1)
        local_text = codec.render(row, generation=True)
        local_ids = codec.encode(local_text)
        rendered = post_json(base + "/apply-template", payload, timeout)["prompt"]
        server_ids = post_json(base + "/tokenize", {"content": rendered}, timeout)["tokens"]
        server_count = post_json(base + "/v1/chat/completions/input_tokens", payload, timeout)["input_tokens"]
        if (rendered, server_ids, server_count) != (local_text, local_ids, len(local_ids)):
            raise ValueError(f"Hy4 template/token parity failed for {row['id']}")
        checked += 1
        modes.add(row["think"])
        if checked == limit:
            break
    if checked != limit or modes != {True, False}:
        raise ValueError("Parity sample must have the requested number of prompts and both thinking modes")
    return {"matched": checked, "modes": ["high", "no_think"]}
