"""Build an approved replacement evaluation and matching pilot pool in one step."""
import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

from .evaluation import freeze_sets, item
from .eval_answers import number_answer
from .jsonl import read_rows, sha256_file
from .pool import Exclusions, build_pool, digest, normalized, overlap_text, problem_url, word_tokens
from .shards import SEQUENCE_LENGTH, Codec
from .verify import Sandbox

SOURCE = ("hy4-m4-procedural", "2", "loop_data/refreeze.py", "project-generated")
FAMILIES = {
    "boolean_expressions": "modular_trace",
    "navigate": "route_rotation",
    "object_counting": "inventory_queries",
    "penguins_in_a_table": "deduction_order",
    "reasoning_about_colored_objects": "tracking_swaps",
    "temporal_sequences": "bracket_completion",
}


def fresh_problem(family, r):
    if family == "modular_trace":
        modulus = r.randrange(47, 149)
        x = start = r.randrange(1, modulus)
        operations = []
        for _ in range(12):
            a, b, k = r.randrange(2, 10), r.randrange(1, 20), r.randrange(2, 5)
            operations.append(f"If x is divisible by {k}, add {b}; otherwise multiply by {a} and subtract {b}.")
            x = (x + b if x % k == 0 else a * x - b) % modulus
        return f"x starts at {start}. Reduce x modulo {modulus} after each step.\n" + "\n".join(operations) + "\nWhat is the final x?", str(x)
    if family == "route_rotation":
        facing = r.randrange(4)
        directions = ("north", "east", "south", "west")
        vectors = ((0, 1), (1, 0), (0, -1), (-1, 0))
        initial = directions[facing]
        x = y = 0
        steps = []
        for _ in range(15):
            turn = r.choice((1, 2, 3))
            length = r.randrange(1, 25)
            facing = (facing + turn) % 4
            dx, dy = vectors[facing]
            x, y = x + length * dx, y + length * dy
            steps.append(f"{90 * turn}° clockwise then forward {length}")
        return (f"Start facing {initial}. Execute these movements in order, keeping the final heading of each: "
                + "; ".join(steps) + ". What is the Manhattan distance to the start?", str(abs(x) + abs(y)))
    if family == "inventory_queries":
        weights = r.sample(range(2, 30), 12)
        lower = r.randrange(12, 26)
        upper = lower + r.randrange(8, 20)
        divisor = r.randrange(3, 6)
        triples = [(a, b, c) for i, a in enumerate(weights) for j, b in enumerate(weights[i + 1:], i + 1)
                   for c in weights[j + 1:]]
        answer = sum(lower <= sum(group) <= upper and sum(group) % divisor == 0 for group in triples)
        return (f"The distinct weights of twelve labeled parcels are {weights}. How many unordered groups of "
                f"exactly three parcels weigh between {lower} and {upper} inclusive and have total weight "
                f"divisible by {divisor}?", str(answer))
    if family == "deduction_order":
        order = r.sample(list("ABCDEFGHJKLMNP"), 9)
        pairs = list(zip(order, order[1:]))
        for _ in range(6):
            left, right = sorted(r.sample(range(len(order)), 2))
            pairs.append((order[left], order[right]))
        clues = [(order[a], order[b]) if isinstance(a, int) else (a, b) for a, b in pairs]
        r.shuffle(clues)
        first, last = sorted(r.sample(range(len(order)), 2))
        return ("A schedule contains each of these labels once: " + ", ".join(sorted(order))
                + ". Precedence constraints (first before second): "
                + ", ".join(f"{a}<{b}" for a, b in clues)
                + f". How many labels occur strictly between {order[first]} and {order[last]}?",
                str(last - first - 1))
    if family == "tracking_swaps":
        start = r.sample(range(10, 100), 9)
        state = start[:]
        swaps = [r.sample(range(len(state)), 2) for _ in range(18)]
        for a, b in swaps:
            state[a], state[b] = state[b], state[a]
        slot = r.randrange(len(state))
        return (f"The tokens in slots 1 through 9 start as {start}. Apply these slot swaps in order: "
                + ", ".join(f"({a + 1},{b + 1})" for a, b in swaps)
                + f". Which token is in slot {slot + 1} now?", str(state[slot]))
    if family == "bracket_completion":
        pairs = {"[": "]", "(": ")", "{": "}", "<": ">"}
        stack, chars = [], []
        for _ in range(62):
            if stack and r.random() < .37:
                chars.append(pairs[stack.pop()])
            else:
                stack.append(r.choice(tuple(pairs)))
                chars.append(stack[-1])
        if not stack:
            stack.append("[")
            chars.append("[")
        return ("Append the shortest suffix that makes this a correctly nested bracket string: "
                + "".join(chars), "".join(pairs[ch] for ch in reversed(stack)))
    raise ValueError(f"Unknown replacement family: {family}")


def candidate_key(row):
    return digest(normalized(row["stem"])), problem_url(row["source"].get("url"))


def replace_sets(original, families, recent):
    """Replace selected family slots one for one, maintaining both set sizes."""
    sets = {}
    used_text = set()
    used_urls = set()
    used_ids = set()
    for split, rows in original.items():
        sets[split] = [row for row in rows if row["difficulty"] not in families]
        for row in rows:
            key, url = candidate_key(row)
            used_text.add(key)
            used_ids.add(row["id"])
            if url:
                used_urls.add(url)

    def accept(row):
        key, url = candidate_key(row)
        if key in used_text or row["id"] in used_ids or (url and url in used_urls):
            raise ValueError(f"Replacement duplicates an existing evaluation item: {row['id']}")
        used_text.add(key)
        used_ids.add(row["id"])
        if url:
            used_urls.add(url)

    external = iter(recent)
    drops = []
    for split, rows in original.items():
        removed = [row for row in rows if row["difficulty"] in families]
        # Recent vetted items supplement held-out; the probe retains per-family replacement coverage.
        for index, old in enumerate(removed):
            drops.append({"id": old["id"], "reason": "v2_family_swap"})
            replacement = next(external, None) if split == "heldout" else None
            if replacement is None:
                family = FAMILIES[old["difficulty"]]
                key = digest("hy4-m4-v2:" + old["id"])
                stem, answer = fresh_problem(family, random.Random(int(key, 16)))
                replacement = item(SOURCE, f"{split}-{index}", stem, "reasoning", family,
                                   {"kind": "exact", "answer": answer}, task=family)
            accept(replacement)
            sets[split].append({**replacement, "split": split, "evaluation": True})
    if next(external, None) is not None:
        raise ValueError("More recent items than held-out replacement slots")
    if not drops:
        raise ValueError("No evaluation items matched the requested families")
    return sets, drops


def recent_items(path, external_blocklists):
    if not path:
        return []
    blocked = Exclusions()
    ids = set()
    for blocklist in external_blocklists:
        for row in read_rows(blocklist):
            ids.add(row["id"])
            for text in (row.get("stem"), row.get("prompt")):
                if text:
                    blocked.add(text, row.get("bucket") or row.get("kind"))
    sandbox = None
    result = []
    for raw in read_rows(path):
        repo, revision, path_, license_ = (raw["source"][key] for key in ("repo", "revision", "path", "license"))
        bucket, stem, check = raw["bucket"], raw["stem"], raw["check"]
        if bucket == "math" and check["kind"] == "math" and number_answer(check["answer"]) is not None:
            pass
        elif bucket == "code" and check["kind"] == "code" and len({a for a, _ in check["cases"]}) >= 4:
            sandbox = sandbox or Sandbox(wall_timeout=6)
            if not all(sandbox.run(raw["reference"], a, b) for a, b in check["cases"]):
                raise ValueError(f"Fresh reference failed for {raw['id']}")
        else:
            raise ValueError(f"Fresh item must have numeric gold or tested fixed-output code: {raw['id']}")
        if not 0 < len(stem) <= 6000 or raw["id"] in ids or blocked.overlaps(
                digest(normalized(stem)), word_tokens(overlap_text(stem, bucket))):
            raise ValueError(f"Fresh item is too long or overlaps a blocklist: {raw['id']}")
        source = {**raw["source"], "upstream_id": raw["id"]}
        row = item((repo, revision, path_, license_), raw["id"], stem, bucket, raw["difficulty"], check)
        result.append({**row, "id": raw["id"], "source": source})
    return result


def refreeze(original, output, families, cache, tokenizer, exclusions, recent):
    if output.exists():
        raise ValueError("Choose a fresh v2 output directory")
    manifest = json.loads((original / "evaluation-manifest.json").read_text())
    sets = {}
    for split in ("heldout", "probe"):
        path = original / (split + ".jsonl")
        if sha256_file(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Original {split} hash differs")
        sets[split] = list(read_rows(path))
    old_sets = [original / "heldout.jsonl", original / "probe.jsonl"]
    new_sets, swaps = replace_sets(sets, families, recent_items(recent, [*exclusions, *old_sets]))
    old_drop_path = original / manifest["drop_log"]["path"]
    if sha256_file(old_drop_path) != manifest["drop_log"]["sha256"]:
        raise ValueError("Original drop log hash differs")
    drops = [*read_rows(old_drop_path), *swaps]
    upstream = {"selection_salt": "hy4-m4-v2", "replaced_families": families,
                "input_sha256": {"v1_manifest": sha256_file(original / "evaluation-manifest.json")},
                "blocklist_sha256": {str(path): sha256_file(path) for path in exclusions}}
    if recent:
        upstream["input_sha256"]["recent_candidates"] = sha256_file(recent)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".refreeze-", dir=output.parent) as temp:
        stage = Path(temp) / output.name
        result = freeze_sets(stage, new_sets, drops, upstream)
        codec = Codec("hy4", tokenizer)
        for row in [*new_sets["heldout"], *new_sets["probe"]]:
            if (codec.has_controls(row["prompt"]) or len(codec.encode(codec.render(row, True))) > 3071):
                raise ValueError(f"Replacement does not fit the evaluation cap: {row['id']}")
        blocklists = [*exclusions, *old_sets, stage / "heldout.jsonl", stage / "probe.jsonl"]
        build_pool(cache, "pilot", blocklists, stage / "pilot-pool.jsonl", codec=codec,
                   max_prefix_tokens=SEQUENCE_LENGTH - 129, balance=True)
        pool_manifest = stage / "pilot-pool.manifest.json"
        pool_manifest.write_text(pool_manifest.read_text().replace(str(stage), str(output)))
        for name in ("radiance-m350.yaml", "tokenizer-sha256.json", "betterbench-exclusions.jsonl"):
            if (original / name).is_file():
                shutil.copyfile(original / name, stage / name)
        hashes = [f"{sha256_file(path)}  {path.name}\n" for path in sorted(stage.iterdir())]
        (stage / "SHA256SUMS").write_text("".join(hashes))
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", action="append", choices=FAMILIES, required=True)
    parser.add_argument("--pool-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--recent-items", type=Path)
    args = parser.parse_args()
    print(json.dumps(refreeze(args.original, args.output, list(dict.fromkeys(args.family)),
                              args.pool_cache, args.tokenizer_dir, args.exclude, args.recent_items), indent=2))


if __name__ == "__main__":
    main()
