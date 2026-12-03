"""Check out/m4-prep-v3 against v2: line-filter identity, strata, disjointness, loaders. Prints JSON."""
import json
import sys
from collections import Counter
from pathlib import Path

from loop_data.calibrate import calibrate
from loop_data.evaluation import staging_half
from loop_data.jsonl import read_rows, sha256_file
from loop_data.pool import digest, normalized

v2, v3 = Path(sys.argv[1]), Path(sys.argv[2])
out = {}
drop = lambda row: row["bucket"] == "math" and row["difficulty"] == "Level 3"
for name in ("heldout", "probe", "m8-half-a"):
    old = (v2 / f"{name}.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(line for line in old if not drop(json.loads(line)))
    new = (v3 / f"{name}.jsonl").read_text(encoding="utf-8")
    rows = list(read_rows(v3 / f"{name}.jsonl"))
    out[name] = {"v2": len(old), "v3": len(rows), "equals_v2_line_filter": kept == new,
                 "math_level3_left": sum(map(drop, rows)),
                 "strata_v2": dict(Counter(r["bucket"] + "/" + r["difficulty"]
                                           for r in map(json.loads, old) if r["bucket"] == "math")),
                 "strata_v3": dict(Counter(r["bucket"] + "/" + r["difficulty"] for r in rows if r["bucket"] == "math"))}
held = list(read_rows(v3 / "heldout.jsonl"))
probe = list(read_rows(v3 / "probe.jsonl"))
half = list(read_rows(v3 / "m8-half-a.jsonl"))
ids = lambda rows: {r["id"] for r in rows}
out["half_is_staging_half_of_heldout"] = ids(staging_half(held)) == ids(half)
out["half_subset_heldout"] = ids(half) <= ids(held)
out["heldout_probe_disjoint"] = not (ids(held) & ids(probe))
pool = list(read_rows(v3 / "pilot-pool.jsonl"))
eval_ids = ids(held) | ids(probe)
eval_text = {digest(normalized(r["stem"])) for r in held + probe}
pool_text = set()
for r in pool:
    for m in r.get("messages", []):
        pool_text.add(digest(normalized(m["content"])))
    for key in ("stem", "prompt"):
        if r.get(key):
            pool_text.add(digest(normalized(r[key])))
out["pool_rows"] = len(pool)
out["pool_id_overlap"] = len(ids(pool) & eval_ids)
out["pool_exact_text_overlap"] = len(pool_text & eval_text)
v2_l3 = {r["id"] for r in read_rows(v2 / "heldout.jsonl") if drop(r)} | {r["id"] for r in read_rows(v2 / "probe.jsonl") if drop(r)}
out["dropped_ids_in_pool"] = len(v2_l3 & ids(pool))
manifest = json.loads((v3 / "evaluation-manifest.json").read_text())
out["manifest_hashes_ok"] = all(sha256_file(v3 / f"{s}.jsonl") == e["sha256"] for s, e in manifest["splits"].items()) \
    and sha256_file(v3 / manifest["drop_log"]["path"]) == manifest["drop_log"]["sha256"]
out["manifest_excluded"] = manifest["excluded"]
out["drop_log_rows"] = sum(1 for _ in read_rows(v3 / "evaluation-drops.jsonl"))
out["pool_bytes_identical"] = all(sha256_file(v2 / n) == sha256_file(v3 / n) for n in
                                  ("pilot-pool.jsonl", "pilot-pool.manifest.json", "radiance-m350.yaml",
                                   "tokenizer-sha256.json", "betterbench-exclusions.jsonl"))
pm = json.loads((v3 / "pilot-pool.manifest.json").read_text())
out["pool_manifest_sha_ok"] = pm["pool_sha256"] == sha256_file(v3 / "pilot-pool.jsonl")
out["eval_flag_all"] = all(r.get("evaluation") is True for r in held + probe)
print(json.dumps(out, indent=1))
