"""Measure pilot attrition from terminal requests through usable training rows."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .jsonl import read_rows, sha256_file

MIN_STRATUM = 50
MAX_DROP_GAP = 0.20
MAX_TRUNCATION = 0.15
PILOT_ROWS = 2_600


def check_tokenizer(config, directory):
    pinned = json.loads(config.read_text())["tokenizer_sha256"]
    if set(pinned) != {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}:
        raise ValueError("The m350 config must pin all three tokenizer assets")
    for name, expected in pinned.items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Tokenizer hash differs for {name}")
    return pinned


def audit(raw_path, shards_dir):
    manifest = json.loads((shards_dir / "manifest.json").read_text())
    kept = {}
    for path in manifest["files"]:
        for row in read_rows(shards_dir / path):
            if row["split"] != "train":
                continue
            if row["id"] in kept:
                raise ValueError(f"Duplicate shard ID: {row['id']}")
            kept[row["id"]] = row["length"], row["think"]

    groups = defaultdict(Counter)
    observed = set()
    fingerprint = manifest["teacher"]["run_fingerprint"] if manifest["teacher"] else None
    for row in read_rows(raw_path):
        if row["split"] != "train":
            continue
        key = row["id"]
        if fingerprint is None:
            fingerprint = row["run_fingerprint"]
        if key in observed or row.get("dry_run") or row["run_fingerprint"] != fingerprint:
            raise ValueError(f"Duplicate ID or mismatched teacher run: {key}")
        observed.add(key)
        repo, bucket = row["source"]["repo"], row["bucket"]
        difficulty = row["difficulty"]
        mode = "think" if row["think"] else "direct"
        active, think = kept.get(key, (0, row["think"]))
        if think != row["think"]:
            raise ValueError(f"Shard mode differs for {key}")
        finish = row["completion"].get("finish_reason")
        for names in (("all",), ("mode", mode), ("bucket", bucket, mode),
                      ("source", bucket, repo, mode),
                      ("difficulty", bucket, difficulty, mode),
                      ("source_difficulty", bucket, repo, difficulty, mode)):
            c = groups[names]
            c["attempted"] += 1
            c["kept"] += int(active > 0)
            c["active_tokens"] += active
            reasoning = row["completion"].get("reasoning_tokens")
            if type(reasoning) is int and reasoning > 0:
                c["reasoning_tokens"] += reasoning
                c["reasoning_token_samples"] += 1
            elif row["completion"].get("reasoning"):
                c["reasoning_chars"] += len(row["completion"]["reasoning"])
                c["reasoning_char_samples"] += 1
            c["truncated"] += int(finish == "length")
            c["request_errors"] += int(finish == "request_error")
    if kept.keys() - observed or not observed:
        raise ValueError("Training shards must match a nonempty raw collection export")

    flags = []
    summaries = {}
    for names, counts in sorted(groups.items()):
        attempted = counts["attempted"]
        rate = 1 - counts["kept"] / attempted
        truncation = counts["truncated"] / attempted
        name = "/".join(names)
        summaries[name] = {**counts, "drop_rate": rate, "truncation_rate": truncation}
        if names[0] == "all" and counts["request_errors"]:
            flags.append({"group": name, "reason": "request_error"})
        if attempted >= MIN_STRATUM and truncation > MAX_TRUNCATION:
            flags.append({"group": name, "reason": "truncation"})
        if names[0] not in {"source", "difficulty", "source_difficulty"} or attempted < MIN_STRATUM:
            continue
        # Compare source drop rates within mode and difficulty within task bucket and mode.
        parent = (groups["mode", names[-1]] if names[0] == "source"
                  else groups["bucket", names[1], names[-1]])
        other_n = parent["attempted"] - attempted
        if other_n >= MIN_STRATUM:
            other_rate = 1 - (parent["kept"] - counts["kept"]) / other_n
            if rate - other_rate > MAX_DROP_GAP + 1e-12:
                flags.append({"group": name, "reason": "drop_rate_skew", "peer_drop_rate": other_rate})

    kept_rows = groups[("all",)]["kept"]
    if kept_rows >= PILOT_ROWS:
        for bucket, target in {"math": .40, "code": .25, "science": .15, "chat": .20}.items():
            share = sum(groups["bucket", bucket, mode]["kept"] for mode in ("direct", "think")) / kept_rows
            if abs(share - target) > .10:
                flags.append({"group": bucket, "reason": "kept_mix", "share": share, "target": target})
        think_share = groups["mode", "think"]["kept"] / kept_rows
        if abs(think_share - .50) > .10:
            flags.append({"group": "think", "reason": "kept_mix", "share": think_share, "target": .50})
    return {"pause": bool(flags), "flags": flags, "pilot_rows_target": PILOT_ROWS,
            "pilot_rows_met": kept_rows >= PILOT_ROWS,
            "groups": summaries}


def generated_tokens(raw_path):
    """Generated tokens over every journaled result (kept, dropped and truncated), all splits."""
    total = 0
    for row in read_rows(raw_path):
        tokens = row["completion"].get("completion_tokens")
        total += tokens if type(tokens) is int and tokens > 0 else 0
    return total


def read_timing(path):
    """Lines `label start_epoch end_epoch cumulative_generated_tokens`, one per batch, in order."""
    batches, previous = [], 0
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        label, start, end, tokens = line.split()
        seconds, tokens = float(end) - float(start), int(tokens)
        if seconds <= 0 or tokens < previous:
            raise ValueError(f"Bad timing line: {line!r}")
        batches.append({"batch": label, "seconds": seconds, "tokens": tokens - previous,
                        "tok_s": (tokens - previous) / seconds})
        previous = tokens
    return batches


def clip(text, limit):
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + f" […{len(text) - limit} more chars]"


def percent(value):
    return f"{100 * value:.1f}%"


def summary(raw_path, verified_path, shards_dir, verify_report=None, timing=None, chars=600):
    """Markdown evidence for Gate 2: counts, drop rates, flags, throughput and sample pairs."""
    data = audit(raw_path, shards_dir)
    groups = data["groups"]
    raw = {row["id"]: row for row in read_rows(raw_path) if row["split"] == "train"}
    lines = [f"# Gate 2 summary ({len(raw)} train attempts)", ""]
    total = groups["all"]
    lines += [f"- Kept train rows: **{total['kept']}** of {total['attempted']} attempted "
              f"(drop {percent(total['drop_rate'])}, truncation {percent(total['truncation_rate'])}); "
              f"target {data['pilot_rows_target']}, met: **{data['pilot_rows_met']}**.",
              f"- Active (non-pad) tokens in kept rows: {total['active_tokens']:,}.",
              f"- Pause: **{data['pause']}**; flags: "
              + (", ".join(f"{flag['group']} {flag['reason']}" for flag in data["flags"]) or "none") + ".", ""]

    lines += ["## Kept mix", "", "| bucket | direct kept/attempted | think kept/attempted | kept share |",
              "|---|---:|---:|---:|"]
    for bucket in ("math", "code", "science", "chat"):
        cells, kept = [], 0
        for mode in ("direct", "think"):
            g = groups.get(f"bucket/{bucket}/{mode}", {"kept": 0, "attempted": 0})
            cells.append(f"{g['kept']}/{g['attempted']}")
            kept += g["kept"]
        lines.append(f"| {bucket} | {cells[0]} | {cells[1]} | {percent(kept / max(total['kept'], 1))} |")
    lines.append("")

    lines += ["## Drop and truncation rates by source and difficulty", "",
              "| group | attempted | kept | drop | truncated |", "|---|---:|---:|---:|---:|"]
    for name, g in groups.items():
        if name.split("/")[0] in {"mode", "bucket", "source", "difficulty"}:
            lines.append(f"| {name} | {g['attempted']} | {g['kept']} | {percent(g['drop_rate'])} "
                         f"| {percent(g['truncation_rate'])} |")
    lines.append("")

    if verify_report:
        counts = json.loads(verify_report.read_text())
        counts = counts.get("counts", counts)
        lines += ["## Verification outcomes", "", "```", json.dumps(counts, indent=1, sort_keys=True), "```", ""]

    if timing:
        batches = read_timing(timing)
        lines += ["## Measured throughput (generated tokens, all results)", "",
                  "| batch | wall | generated tokens | tok/s |", "|---|---:|---:|---:|"]
        for b in batches:
            lines.append(f"| {b['batch']} | {b['seconds'] / 60:.1f} min | {b['tokens']:,} | {b['tok_s']:.0f} |")
        seconds = sum(b["seconds"] for b in batches)
        tokens = sum(b["tokens"] for b in batches)
        if seconds and total["kept"]:
            rate = tokens / seconds
            per_kept = seconds / total["kept"]
            left = max(data["pilot_rows_target"] - total["kept"], 0)
            lines += ["", f"- Overall {rate:.0f} tok/s; {total['kept'] / (seconds / 3600):.0f} kept rows per hour; "
                          f"remaining {left} rows ≈ {left * per_kept / 3600:.1f} h at this rate."]
        lines.append("")

    lines += ["## Samples (lowest kept id per bucket and mode)", ""]
    chosen = {}
    for row in read_rows(verified_path):
        key = (row["bucket"], "think" if row["think"] else "direct")
        if row["split"] == "train" and (key not in chosen or row["id"] < chosen[key]["id"]):
            chosen[key] = row
    for (bucket, mode), row in sorted(chosen.items()):
        check = raw.get(row["id"], {}).get("check", {})
        tests = f", {len(check['cases'])} tests" if check.get("kind") == "code" else ""
        lines += [f"### {bucket} / {mode} — `{row['id']}` ({row['source'].get('repo')}, {row['difficulty']}{tests})",
                  "", "**Prompt:**", "", "```", clip(row["messages"][0]["content"], chars), "```"]
        if row.get("reasoning"):
            lines += ["", "**Trace:**", "", "```", clip(row["reasoning"], chars), "```"]
        lines += ["", "**Answer:**", "", "```", clip(row["answer"], chars), "```", ""]
    truncated = sorted(key for key, row in raw.items() if row["completion"].get("finish_reason") == "length")
    if truncated:
        lines += ["## Truncated examples", ""]
        for key in truncated[:2]:
            row = raw[key]
            lines += [f"- `{key}` {row['bucket']}/{'think' if row['think'] else 'direct'}: "
                      f"{row['completion'].get('completion_tokens')} tokens, "
                      f"trace tail `{clip(row['completion'].get('reasoning', '')[-200:], 200)}`"]
        lines.append("")
    return "\n".join(lines), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pin = sub.add_parser("tokenizer")
    pin.add_argument("config", type=Path)
    pin.add_argument("directory", type=Path)
    report = sub.add_parser("audit")
    report.add_argument("raw", type=Path)
    report.add_argument("shards", type=Path)
    tokens = sub.add_parser("tokens", help="Print the cumulative generated tokens in a raw export")
    tokens.add_argument("raw", type=Path)
    brief = sub.add_parser("summary", help="Write the Gate 2 Markdown summary")
    brief.add_argument("raw", type=Path)
    brief.add_argument("verified", type=Path)
    brief.add_argument("shards", type=Path)
    brief.add_argument("--verify-report", type=Path)
    brief.add_argument("--timing", type=Path)
    brief.add_argument("--chars", type=int, default=600)
    args = parser.parse_args()
    if args.command == "tokens":
        print(generated_tokens(args.raw))
        return
    if args.command == "summary":
        text, result = summary(args.raw, args.verified, args.shards, args.verify_report, args.timing, args.chars)
        print(text)
    else:
        result = (check_tokenizer(args.config, args.directory) if args.command == "tokenizer"
                  else audit(args.raw, args.shards))
        print(json.dumps(result, indent=2))
    if result.get("pause"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
