"""Build out/m4-prep-v3 from out/m4-prep-v2 by dropping one stratum (math/Level 3) from every evaluation set.

Owner decision 2026-12-03 11:50 AM. Uses loop_data.evaluation.freeze_sets (same writer refreeze.py uses), so
heldout/probe/m8-half-a, evaluation-drops.jsonl and evaluation-manifest.json are produced the way the tools expect.
The pilot pool, its manifest, the yaml, the tokenizer hash and the exclusions are copied byte-identical.
Run: PYTHONPATH=<loop_data worktree> <venv python> build_v3.py <v2 dir> <v3 dir>
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from loop_data.evaluation import freeze_sets
from loop_data.jsonl import read_rows, sha256_file

DROP_BUCKET, DROP_LEVEL = "math", "Level 3"
REASON = "v3_drop_math_level3"
COPY = ("pilot-pool.jsonl", "pilot-pool.manifest.json", "radiance-m350.yaml", "tokenizer-sha256.json",
        "betterbench-exclusions.jsonl")


def dropped(row):
    return row["bucket"] == DROP_BUCKET and row["difficulty"] == DROP_LEVEL


def main(original, output):
    if output.exists():
        raise SystemExit("Choose a fresh v3 output directory")
    manifest = json.loads((original / "evaluation-manifest.json").read_text())
    sets, drops = {}, []
    for split in ("heldout", "probe"):
        path = original / (split + ".jsonl")
        if sha256_file(path) != manifest["splits"][split]["sha256"]:
            raise SystemExit(f"Original {split} hash differs")
        rows = list(read_rows(path))
        sets[split] = [row for row in rows if not dropped(row)]
        drops += [{"id": row["id"], "reason": REASON} for row in rows if dropped(row)]
    drop_path = original / manifest["drop_log"]["path"]
    if sha256_file(drop_path) != manifest["drop_log"]["sha256"]:
        raise SystemExit("Original drop log hash differs")
    upstream = {"selection_salt": manifest["selection_salt"],
                "replaced_families": manifest.get("replaced_families", []),
                "dropped_strata": [f"{DROP_BUCKET}/{DROP_LEVEL}"],
                "input_sha256": {"v2_manifest": sha256_file(original / "evaluation-manifest.json")},
                "blocklist_sha256": manifest["blocklist_sha256"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".drop-l3-", dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        result = freeze_sets(stage, sets, [*read_rows(drop_path), *drops], upstream)
        for name in COPY:
            shutil.copyfile(original / name, stage / name)
        for path in stage.iterdir():
            path.chmod((original / path.name).stat().st_mode & 0o777)
        hashes = [f"{sha256_file(path)}  {path.name}\n" for path in sorted(stage.iterdir())]
        (stage / "SHA256SUMS").write_text("".join(hashes))
        (stage / "SHA256SUMS").chmod((original / "SHA256SUMS").stat().st_mode & 0o777)
        stage.rename(output)
    print(json.dumps({split: entry["rows"] for split, entry in result["splits"].items()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
