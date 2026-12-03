"""Calibration decision for the frozen evaluation: reweight probe accuracy to held-out strata and name the swap.

Input: the probe graded by `loop_data.evaluation score` (T=1, greedy) and the held-out set it represents.
Rule (fixed before the run): if the held-out-reweighted baseline is above the ceiling (0.75), swap every replaceable
BBH family whose probe accuracy is at least `--min-family` (7 of 8). Families without a procedural replacement are
reported, never swapped. The printed command rebuilds probe, held-out, half A and the pilot pool in a new directory.
"""
import argparse
import json
import shlex
from collections import Counter, defaultdict
from pathlib import Path

from .jsonl import read_rows
from .refreeze import FAMILIES

CEILING = 0.75
MIN_FAMILY = 7 / 8
ASSUMED_SWAPPED_ACCURACY = 0.5


def stratum(row):
    return row["bucket"] + "/" + row["difficulty"]


def calibrate(graded_path, heldout_path, ceiling=CEILING, min_family=MIN_FAMILY):
    graded = list(read_rows(graded_path))
    weights = Counter(stratum(row) for row in read_rows(heldout_path))
    total = sum(weights.values())
    strata = defaultdict(Counter)
    for row in graded:
        counts = strata[stratum(row)]
        counts["n"] += 1
        counts["correct"] += int(row["correct"])
        counts["outcome:" + row["outcome"]] += 1
    missing = set(weights) - set(strata)
    if missing:
        raise ValueError(f"The probe has no items for held-out strata: {sorted(missing)}")
    report = {}
    reweighted = 0.0
    for name in sorted(strata):
        counts = strata[name]
        accuracy = counts["correct"] / counts["n"]
        weight = weights.get(name, 0) / total
        reweighted += weight * accuracy
        report[name] = {"n": counts["n"], "correct": counts["correct"], "accuracy": round(accuracy, 4),
                        "heldout_weight": round(weight, 4),
                        "outcomes": {k[8:]: v for k, v in sorted(counts.items()) if k.startswith("outcome:")}}
    raw = sum(row["correct"] for row in graded) / len(graded)
    candidates = sorted(name.split("/", 1)[1] for name, entry in report.items()
                        if name.startswith("reasoning/") and entry["accuracy"] >= min_family - 1e-12)
    swap = [family for family in candidates if family in FAMILIES] if reweighted > ceiling else []
    projected = reweighted - sum(report["reasoning/" + family]["heldout_weight"]
                                 * (report["reasoning/" + family]["accuracy"] - ASSUMED_SWAPPED_ACCURACY)
                                 for family in swap)
    capped = sum(entry["outcomes"].get("length", 0) for entry in report.values())
    unparsed = sum(entry["outcomes"].get("unparsed", 0) for entry in report.values())
    return {
        "items": len(graded), "baseline_raw": round(raw, 4), "baseline_reweighted": round(reweighted, 4),
        "ceiling": ceiling, "cap_hits": capped, "unparsed": unparsed,
        "decision": "swap" if swap else ("keep_v1" if reweighted <= ceiling else "above_ceiling_no_replaceable_family"),
        "saturated_families": candidates,
        "saturated_without_replacement": [family for family in candidates if family not in FAMILIES],
        "swap_families": swap,
        "projected_reweighted_if_swapped_at_50pct": round(projected, 4) if swap else None,
        "strata": report,
    }


def refreeze_command(swap, original, output, tokenizer, excludes):
    words = ["\"$PY\"", "-m", "loop_data.refreeze", "--original", shlex.quote(str(original)),
             "--output", shlex.quote(str(output))]
    for family in swap:
        words += ["--family", family]
    words += ["--pool-cache", ".cache/data/sources", "--tokenizer-dir", shlex.quote(str(tokenizer))]
    for path in excludes:
        words += ["--exclude", shlex.quote(str(path))]
    return " ".join(words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graded", type=Path, help="Graded probe JSONL from `evaluation score`")
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--ceiling", type=float, default=CEILING)
    parser.add_argument("--min-family", type=float, default=MIN_FAMILY)
    parser.add_argument("--original", type=Path, help="Frozen v1 directory (prints the refreeze command)")
    parser.add_argument("--output", type=Path, help="New directory for the v2 sets")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path(".cache/m4/tokenizer"))
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = calibrate(args.graded, args.heldout, args.ceiling, args.min_family)
    if result["swap_families"] and args.original and args.output:
        result["refreeze_command"] = refreeze_command(result["swap_families"], args.original, args.output,
                                                      args.tokenizer_dir, args.exclude)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
