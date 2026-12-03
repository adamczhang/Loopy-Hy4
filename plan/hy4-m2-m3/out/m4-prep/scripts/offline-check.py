import json
from collections import Counter
from pathlib import Path

from loop_data.audit import percentiles
from loop_data.evaluation import candidates, correctness, scorer_hash
from loop_data.jsonl import read_rows, sha256_file
from loop_data.pool import Exclusions, digest, normalized, overlap_text, pool_order_key, problem_url, word_tokens
from loop_data.refreeze import FAMILIES, replace_sets
from loop_data.shards import Codec

out = Path("/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/m4-prep")
blocks = [
    out.parent / "m2-runner/probes.jsonl", out / "betterbench-exclusions.jsonl", out / "heldout.jsonl", out / "probe.jsonl"
]
codec = Codec("hy4", Path(".cache/m4/tokenizer"))
manifest = json.loads((out / "evaluation-manifest.json").read_text())
raw_drops = list(read_rows(out / manifest["drop_log"]["path"]))
known_wrong = {"333", "414", "2656", "4060", "4559"}
assert known_wrong <= {row["id"].split("/")[-1] for row in raw_drops if row["reason"] == "ambiguous_math_gold"}
assert Counter(row["reason"] for row in raw_drops) == manifest["excluded"]
assert manifest["drop_log"]["sha256"] == sha256_file(out / manifest["drop_log"]["path"])
checked = {}
for split, entry in manifest["splits"].items():
    path = out / (split + ".jsonl")
    assert sha256_file(path) == entry["sha256"]
    rows = list(read_rows(path))
    ids = {r["id"] for r in rows}
    assert len(ids) == entry["rows"] == len(rows)
    checked[split] = rows

pair = {split: {row["id"] for row in rows} for split, rows in checked.items()}
assert pair["m8-half-a"] < pair["heldout"] and not pair["heldout"] & pair["probe"]
assert not (pair["heldout"] | pair["probe"]) & {row["id"] for row in read_rows(blocks[0])}
excluded = {row["id"]: row["reason"] for row in raw_drops}
frozen_gold = {row["id"]: row["check"]["answer"] for split in ("heldout", "probe")
               for row in checked[split] if row["bucket"] == "math"}
for row, _, reason in candidates(Path(".cache/m4/eval")):
    if row["bucket"] != "math":
        break
    if row["id"] in frozen_gold:
        assert not reason and row["check"]["answer"] == frozen_gold[row["id"]], row["id"]
    elif reason:
        assert excluded[row["id"]] == reason, row["id"]

def eval_lengths(rows):
    widths = []
    for row in rows:
        assert not codec.has_controls(row["prompt"])
        width = len(codec.encode(codec.render(row, True)))
        assert width + 3072 + 1 <= 6144
        widths.append(width)
    return {**percentiles(widths), "max": max(widths)}

prefixes = {split: eval_lengths(rows) for split, rows in checked.items()}
replacement, swaps = replace_sets({split: checked[split] for split in ("heldout", "probe")}, list(FAMILIES), [])
assert all(len(replacement[split]) == len(checked[split]) for split in replacement)
new_ids = {r["id"] for rows in replacement.values() for r in rows if r["id"].startswith("hy4-m4-procedural")}
assert len(new_ids) == len(swaps)
for rows in replacement.values():
    generated = [row for row in rows if row["id"] in new_ids]
    if generated:
        eval_lengths(generated)
    for row in generated:
        assert correctness(row, {"finish_reason": "stop", "content": row["check"]["answer"]}, None) == (True, "correct")

pool_manifest = json.loads((out / "pilot-pool.manifest.json").read_text())
assert sha256_file(out / "pilot-pool.jsonl") == pool_manifest["pool_sha256"]
assert codec.fingerprint == pool_manifest["tokenizer"]
blocked = Exclusions()
code_blocked = Exclusions()
ids = set()
urls = set()
for path in blocks:
    assert pool_manifest["exclude_sha256"][str(path)] == sha256_file(path)
    for row in read_rows(path):
        ids.add(row["id"])
        for text in (row.get("stem"), row.get("prompt")):
            if text:
                blocked.add(text, row.get("bucket") or row.get("kind"))
                code_blocked.add(text, "code")
        if isinstance(row.get("source"), dict) and row["source"].get("url"):
            urls.add(problem_url(row["source"]["url"]))

train = []
pool_ids, pool_urls = set(), set()
last = ""
for row in read_rows(out / "pilot-pool.jsonl"):
    order = pool_order_key(row)
    assert last < order
    last = order
    prompt = row["messages"][0]["content"]
    bucket = row["bucket"]
    stem = prompt if bucket == "chat" else prompt.rsplit("\n\n", 1)[0]
    key = digest(normalized(stem))
    assert key == row["id"] and key not in ids and key not in pool_ids
    excl = code_blocked if bucket == "code" else blocked
    assert not excl.overlaps(key, word_tokens(overlap_text(stem, bucket))), key
    url = problem_url(row["source"].get("url"))
    if url:
        assert url not in urls and url not in pool_urls
        pool_urls.add(url)
    pool_ids.add(key)
    assert not codec.has_controls(prompt)
    assert len(codec.encode(codec.render(row, True))) <= 1919
    if row["split"] == "train":
        train.append(row)

def distribution(rows):
    return {"source": Counter(row["source"]["repo"] for row in rows),
            "difficulty": Counter(row["difficulty"] for row in rows),
            "mode": Counter("think" if row["think"] else "direct" for row in rows),
            "bucket": Counter(row["bucket"] for row in rows)}

full = distribution(train)
early = {n: distribution(train[:n]) for n in (500, 2000, 4000)}
largest_gap = {}
for n, dist in early.items():
    largest_gap[n] = {kind: round(max(abs(dist[kind][key] / n - count / len(train))
                                      for key, count in full[kind].items()) * 100, 3)
                      for kind in dist}
    assert max(largest_gap[n].values()) < (6 if n == 500 else 3)

record = {"scorer_sha256": scorer_hash(), "pool_sha256": pool_manifest["pool_sha256"],
          "heldout": len(pair["heldout"]), "probe": len(pair["probe"]), "m8_half_a": len(pair["m8-half-a"]),
          "pool_rows_checked": len(pool_ids), "training_rows": len(train), "training_mix": full,
          "prefix_mix": early, "prefix_max_gap_percentage_points": largest_gap, "eval_prefix_tokens": prefixes,
          "eval_generation_cap": 3072, "code_and_math_gold_drops_verified": dict(manifest["excluded"]),
          "pool_overlap_count": 0, "v2_procedural_candidates_checked_in_memory": len(new_ids)}
(out / "offline-checks.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
