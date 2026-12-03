"""Freeze the pilot calibration and held-out sets, then score paired runs."""
import argparse
import ast
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

from .eval_answers import boxed_contents, grade_answer, number_answer
from .jsonl import atomic_file, read_rows, sha256_file, write_rows
from .pool import Exclusions, code_cases, digest, normalized, overlap_text, problem_url, sample_cases, source_rows, word_tokens
from .verify import Sandbox, math_text

MATH = ("SevenAIGmbH/MATH-lighteval", "0530c78699ea5e8eb5530600900e1f328b48acad",
        "data/test-00000-of-00001.parquet", "MIT")
TACO = ("BAAI/TACO", "d593ed0a2becbbc952230bb89be09189bf1056dc",
        "ALL/test-00000-of-00001.parquet", "Apache-2.0 and upstream licenses")
BBH = ("suzgunmirac/BIG-Bench-Hard", "9ee07bd481feebf959a6b59d61ea57bdcf30964d",
       "bbh", "MIT")
REASONING = (
    "boolean_expressions", "dyck_languages", "formal_fallacies", "geometric_shapes",
    "logical_deduction_seven_objects", "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "temporal_sequences",
    "tracking_shuffled_objects_seven_objects", "word_sorting",
)
SALT = "hy4-m4-eval-v1"
ANSWER = "End with a single line in the form Final answer: <answer>."
PROGRAM = "Return just one fenced Python program that reads stdin and writes stdout. Use no threads."


MULTI_MATH = re.compile(
    r"(?:all (?:possible )?(?:solutions|values|answers)|multiple (?:solutions|answers)|"
    r"if there (?:is|are) more than one|separated by commas?)", re.I,
)
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", re.I | re.S)
FLEXIBLE_CODE = re.compile(
    r"(?:print|output|return) (?:out )?any\b|(?:find) (?:out )?any (?:valid |one |possible |such )*"
    r"(?:answer|solution|of (?:them|the)|permutation|order|sequence|array|path|pair|integer|configuration|matching|"
    r"way|one|example|graph|tree|string|set|construction|partition|rectangle|two|such)|"
    r"(?:if|when) there (?:are|exist) (?:multiple|several|many|more than one) (?:valid |possible |optimal )*"
    r"(?:answers|solutions|options|ways)|"
    r"(?:any|each) (?:valid|possible|optimal|correct) (?:answer|solution)|"
    r"(?:output|print|return) (?:the .{0,75} )?in any order|any order is acceptable|"
    r"absolute (?:or relative )?error|relative error|error of (?:at most|less than)|"
    r"(?:decimal|floating[ -]point) (?:precision|error)|"
    r"decimal places|rounded to|accepted if.{0,140}(?:error|precision)",
    re.I,
)
FLOAT_OUTPUT = re.compile(r"(?<!\S)[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+)(?!\S)")


def boxed_number(solution):
    boxes = list(boxed_contents(solution))
    if not boxes:
        return None
    parsed = [number_answer(box) for box in boxes]
    if parsed[-1] is None or None in parsed or len(set(parsed)) != 1:
        return None
    return math_text(boxes[-1])


def code_drop_reason(question, cases):
    if FLEXIBLE_CODE.search(" ".join(question.split())):
        return "ambiguous_or_tolerance_code"
    if any(FLOAT_OUTPUT.search(stdout) for _, stdout in cases):
        return "numeric_float_code"
    return None


def select_cases(row):
    cases = code_cases(row)
    if not cases:
        return []
    return sample_cases(cases, 4, 24_000)


def item(source, index, stem, bucket, difficulty, check, **origin):
    repo, revision, path, license_ = source
    stem = stem.strip()
    prompt = stem + "\n\n" + (PROGRAM if bucket == "code" else ANSWER)
    return {
        "id": f"{repo}/{origin.get('task', 'test')}/{index}", "stem": stem, "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}], "bucket": bucket, "think": False, "evaluation": True,
        "difficulty": difficulty, "check": check,
        "source": {"repo": repo, "revision": revision, "path": path, "row": index,
                   "license": license_, **origin},
    }


def candidates(cache):
    columns = ("problem", "level", "solution", "type")
    for index, row in enumerate(source_rows(cache / "math.parquet", columns)):
        answer = boxed_number(row["solution"])
        boxes = list(boxed_contents(row["solution"]))
        if row["level"] not in {"Level 3", "Level 4", "Level 5"}:
            drop = "outside_math_levels"
        elif (len(boxes) > 1 and answer is None) or MULTI_MATH.search(row["problem"]):
            drop = "ambiguous_math_gold"
        elif answer is None:
            drop = "non_numeric_math_gold"
        else:
            drop = None
        yield (item(MATH, index, row["problem"], "math", row["level"],
                    {"kind": "math", "answer": answer}, subject=row["type"]), None, drop)

    columns = ("question", "input_output", "starter_code", "picture_num", "difficulty", "url", "solutions")
    for index, row in enumerate(source_rows(cache / "taco.parquet", columns)):
        cases = select_cases(row)
        drop = code_drop_reason(row["question"], code_cases(row) or [])
        if not drop and (not cases or row["difficulty"] not in {"EASY", "MEDIUM", "MEDIUM_HARD", "HARD", "VERY_HARD"}):
            drop = "unsupported_code_cases"
        yield (item(TACO, index, row["question"], "code", row["difficulty"],
                    {"kind": "code", "cases": cases}, url=row["url"]), row["solutions"], drop)

    with tarfile.open(cache / "bbh.tar.gz") as archive:
        for task in REASONING:
            name = f"BIG-Bench-Hard-{BBH[1]}/bbh/{task}.json"
            with archive.extractfile(name) as file:
                for index, row in enumerate(json.load(file)["examples"]):
                    yield item(BBH, index, row["input"], "reasoning", task,
                               {"kind": "exact", "answer": row["target"]}, task=task), None, None


def build(cache, excludes, output):
    outputs = [output / name for name in ("heldout.jsonl", "probe.jsonl", "m8-half-a.jsonl", "evaluation-manifest.json", "evaluation-drops.jsonl")]
    if any(path.exists() for path in outputs):
        raise ValueError("Choose an output directory without a frozen evaluation")
    blocked = Exclusions()
    code_blocked = Exclusions()
    forbidden_ids = set()
    for path in excludes:
        for row in read_rows(path):
            forbidden_ids.add(row["id"])
            for text in [row.get("stem"), row.get("prompt"),
                         *(message["content"] for message in row.get("messages", []))]:
                if text:
                    blocked.add(text, row.get("bucket") or row.get("kind"))
                    code_blocked.add(text, "code")
    if not blocked.exact:
        raise ValueError("Provide a nonempty M2 prompt blocklist")

    seen = set()
    urls = set()
    groups = defaultdict(list)
    drops = []
    sandbox = Sandbox(wall_timeout=6)
    for row, reference, drop in candidates(cache):
        stem = row["stem"]
        key = digest(normalized(stem))
        url = problem_url(row["source"].get("url"))
        bucket = row["bucket"]
        if not drop:
            exclusions = code_blocked if bucket == "code" else blocked
            if not 0 < len(stem) <= 6_000 or row["id"] in forbidden_ids or exclusions.overlaps(
                    key, word_tokens(overlap_text(stem, bucket))):
                drop = "external_overlap_or_length"
            elif key in seen or url in urls:
                drop = "duplicate"
            elif bucket == "code":
                solutions = json.loads(reference or "[]")
                if not any(all(sandbox.run(code, stdin, stdout) for stdin, stdout in row["check"]["cases"])
                           for code in solutions[:3] if isinstance(code, str)):
                    drop = "no_passing_reference"
        if drop:
            drops.append({"id": row["id"], "reason": drop})
            continue
        seen.add(key)
        if url:
            urls.add(url)
        groups[row["bucket"], row["difficulty"]].append(row)

    result = {"heldout": [], "probe": []}
    for (bucket, _), rows in sorted(groups.items()):
        rows.sort(key=lambda row: digest(SALT + row["id"]))
        n_probe = min(len(rows) // 2, 16 if bucket == "math" else 6 if bucket == "code" else 8)
        for split, subset in (("probe", rows[:n_probe]), ("heldout", rows[n_probe:])):
            result[split].extend({**row, "split": split} for row in subset)
    upstream = {"selection_salt": SALT,
                "input_sha256": {name: sha256_file(cache / name)
                                 for name in ("math.parquet", "taco.parquet", "bbh.tar.gz")},
                "blocklist_sha256": {str(path): sha256_file(path) for path in excludes}}
    return freeze_sets(output, result, drops, upstream)


def staging_half(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["bucket"], row["difficulty"]].append(row)
    chosen = []
    odd_remainders = []
    for _, group in sorted(groups.items()):
        group.sort(key=lambda row: digest("hy4-m4-half-a:" + row["id"]))
        half, odd = divmod(len(group), 2)
        chosen.extend(group[:half])
        if odd:
            odd_remainders.append(group[half])
    chosen.extend(sorted(odd_remainders, key=lambda row: digest("hy4-m4-half-a:" + row["id"]))
                  [:len(odd_remainders) // 2])
    return chosen


def freeze_sets(output, sets, drops, upstream):
    manifest = {**upstream, "splits": {},
                "paired_power_design": {"alpha_two_sided": 0.05, "delta": 0.02, "power": 0.8,
                                        "n80_by_discordance": {"0.10": 1960, "0.15": 2941, "0.25": 4903},
                                        "assumption": "independent paired items, normal approximation"}}
    drop_path = output / "evaluation-drops.jsonl"
    write_rows(drop_path, sorted(drops, key=lambda row: row["id"]))
    manifest["excluded"] = dict(Counter(row["reason"] for row in drops))
    manifest["drop_log"] = {"path": drop_path.name, "sha256": sha256_file(drop_path)}
    rows_by_set = {**sets, "m8-half-a": staging_half(sets["heldout"])}
    for split, rows in rows_by_set.items():
        path = output / (split + ".jsonl")
        write_rows(path, sorted(rows, key=lambda row: row["id"]))
        manifest["splits"][split] = {
            "rows": len(rows), "by_bucket": dict(Counter(row["bucket"] for row in rows)),
            "by_difficulty": {bucket: dict(Counter(row["difficulty"] for row in rows if row["bucket"] == bucket))
                              for bucket in ("math", "code", "reasoning")},
            "sha256": sha256_file(path),
        }
    with atomic_file(output / "evaluation-manifest.json") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    return manifest


def python_answer(content):
    if len(content) > 50_000:
        return None
    fenced = list(CODE_BLOCK.finditer(content))
    if len(fenced) > 1:
        return None
    source = fenced[0][1] if fenced else content.strip()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return source if tree.body else None


def correctness(row, completion, sandbox):
    finish = completion.get("finish_reason")
    if finish != "stop":
        return False, finish or "missing_finish_reason"
    content = completion.get("content")
    if not isinstance(content, str) or not content.strip() or completion.get("refusal") or completion.get("tool_calls"):
        return False, "invalid_format"
    check = row["check"]
    if check["kind"] == "code":
        source = python_answer(content)
        if source is None:
            return False, "unparsed"
        result = sandbox.check("```python\n" + source + "\n```", check["cases"])
    elif check["kind"] in {"math", "exact"}:
        result = grade_answer(content, check, row.get("difficulty"), row.get("stem", ""))
    else:
        raise ValueError(f"Unknown evaluation check {check['kind']}")
    return (False, "unparsed") if result is None else (result, "correct" if result else "wrong")


def scorer_hash():
    directory = Path(__file__).parent
    return digest("".join(sha256_file(directory / name)
                          for name in ("evaluation.py", "eval_answers.py", "verify.py", "pool.py")))


def score(evaluation, completions):
    items = {row["id"]: row for row in read_rows(evaluation)}
    report = {}
    fingerprint = scorer_hash()
    sandbox = Sandbox(wall_timeout=6) if any(row["bucket"] == "code" for row in items.values()) else None
    for row in read_rows(completions):
        key = row["id"]
        if key in report or key not in items or row.get("dry_run") or row.get("messages") != items[key]["messages"]:
            raise ValueError(f"Duplicate or unexpected completion: {key}")
        correct, outcome = correctness(items[key], row["completion"], sandbox)
        if outcome in {"request_error", "prompt_too_long_or_control_token", "missing_finish_reason"}:
            raise ValueError(f"Request failed for {key}. A complete run is required for evaluation.")
        report[key] = {"id": key, "bucket": items[key]["bucket"], "difficulty": items[key]["difficulty"],
                       "correct": correct, "outcome": outcome, "scorer_sha256": fingerprint}
    if report.keys() != items.keys():
        raise ValueError("A complete run is required for evaluation")
    return [report[key] for key in sorted(report)]


def paired(base, variant):
    before = {row["id"]: row for row in base}
    after = {row["id"]: row for row in variant}
    if not before or before.keys() != after.keys() or len(before) != len(base) or len(after) != len(variant):
        raise ValueError("Paired scoring requires identical nonempty sets of unique IDs")
    fingerprints = {row.get("scorer_sha256") for row in [*base, *variant]}
    if len(fingerprints) != 1:
        raise ValueError("Regrade both arms with the same scorer")
    n = len(before)
    wins = sum(after[key]["correct"] and not row["correct"] for key, row in before.items())
    losses = sum(row["correct"] and not after[key]["correct"] for key, row in before.items())
    discordant = wins + losses
    p_value = min(1, 2 * sum(math.comb(discordant, i) / (1 << discordant)
                             for i in range(min(wins, losses) + 1)))
    delta = (wins - losses) / n
    half_width = NormalDist().inv_cdf(0.975) * math.sqrt((discordant / n - delta ** 2) / n)
    return {"n": n, "wins": wins, "losses": losses,
            "base_accuracy": sum(row["correct"] for row in base) / n,
            "variant_accuracy": sum(row["correct"] for row in variant) / n,
            "delta": delta, "mcnemar_p": p_value,
            "discordance": discordant / n, "difference_ci95": [delta - half_width, delta + half_width]}


def paired_report(base, variant):
    primary = paired(base, variant)
    base_capped = {row["id"] for row in base if row["outcome"] == "length"}
    variant_capped = {row["id"] for row in variant if row["outcome"] == "length"}
    capped = base_capped | variant_capped
    primary.update(base_cap_hits=len(base_capped), variant_cap_hits=len(variant_capped))
    if capped != {row["id"] for row in base}:
        primary["jointly_uncapped"] = paired([row for row in base if row["id"] not in capped],
                                             [row for row in variant if row["id"] not in capped])
    return primary


def stability(evaluation, first_path, second_path):
    items = {row["id"] for row in read_rows(evaluation)}
    runs = []
    for path in (first_path, second_path):
        rows = {}
        for row in read_rows(path):
            key = row["id"]
            if key in rows or row.get("dry_run"):
                raise ValueError(f"Unexpected stability response: {key}")
            completion = row["completion"]
            if completion.get("finish_reason") not in {"stop", "length"}:
                raise ValueError(f"Invalid stability response: {key}")
            rows[key] = tuple(completion.get(name) for name in ("content", "reasoning", "finish_reason", "completion_tokens"))
        if rows.keys() != items:
            raise ValueError("Stability runs must cover the complete probe")
        runs.append(rows)
    changed = sorted(key for key in items if runs[0][key] != runs[1][key])
    return {"identical": not changed, "total": len(items), "changed_ids": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("build")
    freeze.add_argument("--cache", type=Path, required=True)
    freeze.add_argument("--exclude", type=Path, action="append", required=True)
    freeze.add_argument("--output", type=Path, required=True)
    grade = sub.add_parser("score")
    grade.add_argument("evaluation", type=Path)
    grade.add_argument("completions", type=Path)
    grade.add_argument("output", type=Path)
    compare = sub.add_parser("paired")
    compare.add_argument("base", type=Path)
    compare.add_argument("variant", type=Path)
    compare.add_argument("--exclude", type=Path, help="Exclude half A to report half B")
    stable = sub.add_parser("stability")
    stable.add_argument("evaluation", type=Path)
    stable.add_argument("first", type=Path)
    stable.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.cache, args.exclude, args.output)
    elif args.command == "score":
        rows = score(args.evaluation, args.completions)
        write_rows(args.output, rows)
        groups = {"all": rows}
        for bucket in ("math", "code", "reasoning"):
            groups[bucket] = [row for row in rows if row["bucket"] == bucket]
        strata = defaultdict(Counter)
        for row in rows:
            strata[row["bucket"] + "/" + row["difficulty"]][row["outcome"]] += 1
        result = {"scorer_sha256": scorer_hash(), "outcomes": {
            name: dict(Counter(row["outcome"] for row in group)) for name, group in groups.items()},
            "by_difficulty": dict(strata)}
    elif args.command == "paired":
        exclude = {row["id"] for row in read_rows(args.exclude)} if args.exclude else set()
        results = [[row for row in read_rows(path) if row["id"] not in exclude]
                   for path in (args.base, args.variant)]
        result = paired_report(*results)
    else:
        result = stability(args.evaluation, args.first, args.second)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
