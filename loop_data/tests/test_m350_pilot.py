import io
import json
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from loop_data import evaluation
from loop_data.__main__ import build_parser, run
from loop_data.collect import jobs
from loop_data.evaluation import boxed_number, correctness, paired, select_cases
from loop_data.gate2 import audit, check_tokenizer
from loop_data.jsonl import read_rows, sha256_file, write_rows
from loop_data.pool import Exclusions, PILOT_MIX, digest, order_pool, overlap_text, normalized, problem_url, word_tokens
from loop_data.refreeze import FAMILIES, replace_sets


def test_numeric_reference_and_exact_reasoning():
    assert boxed_number(r"therefore $\boxed{\frac{13}{3}}$ units") == "13/3"
    assert boxed_number(r"$\boxed{3}$ and finally $\boxed{\sqrt{2}}$") is None
    assert boxed_number(r"$\boxed{3$") is None
    item = {"check": {"kind": "exact", "answer": "] ) ]"}}
    assert correctness(item, {"finish_reason": "stop", "content": "Final answer: ] ) ]"}, None) == (True, "correct")
    assert correctness(item, {"finish_reason": "length", "content": "] ) ]"}, None) == (False, "length")
    assert correctness(item, {"finish_reason": "stop", "content": "Final answer: ] ] )"}, None) == (False, "wrong")


def test_case_selection_is_bounded_distinct_and_spans_input_lengths():
    inputs = ["x" * n for n in range(1, 40)]
    row = {"picture_num": "None", "input_output": {"inputs": inputs, "outputs": ["1"] * len(inputs)}}
    cases = select_cases(row)
    assert len({stdin for stdin, _ in cases}) == 8
    assert [cases[0][0], cases[-1][0]] == [inputs[0], inputs[-1]]
    row["picture_num"] = "1"
    assert select_cases(row) == []
    assert problem_url("https://www.codeforces.com/problemset/problem/1024/B") == problem_url(
        "http://codeforces.com/contest/1024/problem/B?tracking=yes"
    )


def test_mcnemar_matches_exact_binomial_and_requires_the_same_items():
    before = [{"id": str(i), "correct": i == 0} for i in range(4)]
    after = [{"id": str(i), "correct": i != 0} for i in range(4)]
    result = paired(before, list(reversed(after)))
    assert (result["wins"], result["losses"], result["delta"], result["mcnemar_p"]) == (3, 1, 0.5, 0.625)
    with pytest.raises(ValueError, match="identical"):
        paired(before, after[:-1])


def test_tokenizer_pin_and_gate_uses_final_shards(tmp_path):
    config = Path("trainer/configs/hy4-flash-m350-mi300x.json")
    names = json.loads(config.read_text())["tokenizer_sha256"]
    pins = {}
    for name in names:
        path = tmp_path / name
        path.write_text(name)
        pins[name] = sha256_file(path)
    fixture = tmp_path / "trainer.json"
    fixture.write_text(json.dumps({"tokenizer_sha256": pins}))
    assert check_tokenizer(fixture, tmp_path) == pins
    path.write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        check_tokenizer(fixture, tmp_path)

    raw = tmp_path / "raw.jsonl"
    write_rows(raw, [
        {"id": f"{group}:{index}", "think": True, "split": "train", "bucket": "code",
         "difficulty": group, "source": {"repo": group}, "run_fingerprint": "m350",
         "completion": {"finish_reason": "length" if group == "hard" and index < 10 else "stop"}}
        for group in ("easy", "hard") for index in range(50)
    ])
    shards = tmp_path / "shards"
    write_rows(shards / "train.jsonl", [
        {"id": f"{group}:{index}", "think": True, "split": "train", "length": 900}
        for group, count in (("easy", 50), ("hard", 30)) for index in range(50 - count, 50)
    ])
    (shards / "manifest.json").write_text(json.dumps(
        {"files": ["train.jsonl"], "teacher": {"run_fingerprint": "m350"}}
    ))
    data = audit(raw, shards)
    assert data["pause"] and not data["pilot_rows_met"]
    assert data["groups"]["all"]["active_tokens"] == 72_000
    assert {flag["reason"] for flag in data["flags"]} == {"drop_rate_skew", "truncation"}


@pytest.mark.parametrize(("gold", "actual", "difficulty", "kind"), [
    ("(D)", "Final answer: D", "geometric_shapes", "exact"),
    ("(D)", "Final answer: (D) hexagon", "geometric_shapes", "exact"),
    ("(D)", "**Final answer: (D)**", "geometric_shapes", "exact"),
    ("(D)", "Final answer: **(D)**", "geometric_shapes", "exact"),
    ("] ] )", "Final answer: ]])", "dyck_languages", "exact"),
    ("apple banana cherry", "Final answer: apple, banana, cherry", "word_sorting", "exact"),
    ("2", "Final answer: **2**", "Level 5", "math"),
    ("2", "Final answer: x = 2", "Level 5", "math"),
    ("1/2", r"\boxed{\frac12}", "Level 4", "math"),
    ("100", r"100^\circ", "Level 4", "math"),
    ("5", r"\$5", "Level 3", "math"),
    ("8", r"Final answer: $\boxed{8\text{ cm}}$.", "Level 3", "math"),
    ("3/4", r"Therefore $\boxed{\tfrac{3}{4}}$ meters.", "Level 3", "math"),
    ("12", "Final answer: [12]", "Level 4", "math"),
])
def test_review_formats(gold, actual, difficulty, kind):
    item = {"difficulty": difficulty, "check": {"kind": kind, "answer": gold}}
    assert correctness(item, {"finish_reason": "stop", "content": actual}, None) == (True, "correct")


def test_wrong_values_are_distinct_from_unparsed():
    gold = {"check": {"kind": "math", "answer": "1"}}
    for text, outcome in [("Final answer: -1", "wrong"), ("Final answer: -2, 1", "unparsed"),
                          ("Final answer: two plus an unspecified quantity", "unparsed"),
                          (r"\boxed{-2} and \boxed{1}", "unparsed")]:
        assert correctness(gold, {"finish_reason": "stop", "content": text}, None) == (False, outcome)
    assert boxed_number(r"$\boxed{-2}$ and $\boxed{1}$") is None
    assert boxed_number(r"$\boxed{1/2}$ or $\boxed{\frac12}$") == r"\frac12"


def test_salted_pool_prefix_tracks_bucket_source_difficulty_and_mode():
    # Simulate the original selection bias: each bucket owns a contiguous hash range.
    rows = []
    offset = 0
    for bucket, share in PILOT_MIX.items():
        for index in range(share * 100):
            rows.append({"id": f"{offset + index:08x}", "split": "train", "bucket": bucket,
                         "source": {"repo": f"{bucket}/{index % 2}"}, "difficulty": str(index % 3)})
        offset += share * 100
    order_pool(rows)
    for n in (500, 2_000, 4_000):
        prefix = rows[:n]
        for label, tolerance in ((lambda r: r["bucket"], .045),
                                 (lambda r: r["source"]["repo"], .035),
                                 (lambda r: (r["bucket"], r["difficulty"]), .035)):
            for group in set(map(label, rows)):
                observed = sum(label(r) == group for r in prefix) / n
                target = sum(label(r) == group for r in rows) / len(rows)
                assert abs(observed - target) < tolerance
        assert abs(sum(r["think"] for r in prefix) / n - .5) < .03
    reverse = list(reversed(rows))
    order_pool(reverse)
    assert reverse == rows


def test_code_boilerplate_does_not_hide_real_duplicates():
    first = "Count walks through a city whose streets connect colored doors and towers on every corner"
    alias = first + " during rain"
    other = "Find the largest achievable sum of signed numbers in the final array"
    io = "\n\n**Input:**\nThe first line of input contains one single integer which gives the number of test cases"
    exclusions = Exclusions()
    exclusions.add(first + io, "code")
    assert not exclusions.overlaps(digest(other + io), word_tokens(overlap_text(other + io, "code")))
    assert exclusions.overlaps(digest(alias + io), word_tokens(overlap_text(alias + io, "code")))
    assert exclusions.overlaps(digest(normalized(first + io)), ())


def test_evaluation_cap_is_uniform_and_separate_from_training(tmp_path):
    pool = tmp_path / "pool.jsonl"
    rows = [{"id": str(index), "think": False, "messages": [{"content": "x"}],
             "evaluation": True, "prefix": size}
            for index, size in enumerate((200, 1500))]
    write_rows(pool, rows)

    class Codec:
        def has_controls(self, _):
            return False

        def render(self, row, generation):
            return row["prefix"]

        def encode(self, size):
            return range(size)

    flags = ["collect", "--pool", str(pool), "--output", str(tmp_path / "raw"), "--journal", str(tmp_path / "j"),
             "--model", "hy4", "--profile", "hy4", "--teacher", "m350"]
    parser = build_parser()
    args = parser.parse_args([*flags, "--eval", "--max-tokens", "3072"])
    args.sequence_length = 6144
    assert [n for _, n in jobs(pool, set(), args, Codec())] == [3072, 3072]
    rows[0]["prefix"] = 3072
    write_rows(pool, rows)
    with pytest.raises(ValueError, match="Uniform evaluation"):
        list(jobs(pool, set(), args, Codec()))
    with pytest.raises(ValueError, match="2048 new tokens"):
        run(parser.parse_args([*flags, "--max-tokens", "3072"]))
    with pytest.raises(ValueError, match="3072 new tokens"):
        run(parser.parse_args([*flags, "--eval", "--max-tokens", "3073"]))


def test_evaluation_build_score_and_refreeze_on_fixtures(tmp_path, monkeypatch):
    cache = tmp_path / "sources"
    cache.mkdir()
    math = [
        {"problem": f"Question {color}?", "level": "Level 4", "solution": r"$\boxed{2}$", "type": "fixture"}
        for color in ("yellow", "blue", "red", "green")
    ]
    math += [{"problem": "Find all values of x.", "level": "Level 4",
              "solution": r"$\boxed{-2}$ and $\boxed{1}$", "type": "fixture"}]
    pq.write_table(pa.Table.from_pylist(math), cache / "math.parquet")
    inputs = [str(i) for i in range(4)]
    code = [{"question": question, "input_output": json.dumps({"inputs": inputs, "outputs": inputs}),
             "starter_code": "", "picture_num": "None", "difficulty": "HARD", "url": "",
             "solutions": json.dumps(["print(input())"])}
            for question in ("Echo an integer.", "Print any valid permutation.", "Absolute or relative error at most 0.001.")]
    pq.write_table(pa.Table.from_pylist(code), cache / "taco.parquet")
    task = "boolean_expressions"
    monkeypatch.setattr(evaluation, "REASONING", (task,))
    fixture = json.dumps({"examples": [{"input": f"Rule {i}. Is it true?", "target": "True"} for i in range(4)]}).encode()
    with tarfile.open(cache / "bbh.tar.gz", "w:gz") as archive:
        info = tarfile.TarInfo(f"BIG-Bench-Hard-{evaluation.BBH[1]}/bbh/{task}.json")
        info.size = len(fixture)
        archive.addfile(info, io.BytesIO(fixture))
    blocklist = tmp_path / "exclude.jsonl"
    write_rows(blocklist, [{"id": "m2", "prompt": "Question blue?"}])
    output = tmp_path / "v1"
    manifest = evaluation.build(cache, [blocklist], output)
    assert manifest["excluded"] == {"external_overlap_or_length": 1, "ambiguous_math_gold": 1,
                                    "ambiguous_or_tolerance_code": 2}
    assert manifest["splits"]["heldout"]["rows"] == 5
    assert manifest["splits"]["m8-half-a"]["rows"] == 2
    assert len(list(read_rows(output / "evaluation-drops.jsonl"))) == 4

    heldout = list(read_rows(output / "heldout.jsonl"))
    completions = tmp_path / "raw.jsonl"
    write_rows(completions, [{**row, "completion": {"finish_reason": "stop", "content": {
        "code": "print(input())", "math": "Final answer: **2**", "reasoning": "True",
    }[row["bucket"]]}} for row in heldout])
    grades = evaluation.score(output / "heldout.jsonl", completions)
    assert len(grades) == len(heldout) and all(r["correct"] for r in grades)
    assert {r["scorer_sha256"] for r in grades} == {evaluation.scorer_hash()}
    prior = {"heldout": heldout, "probe": list(read_rows(output / "probe.jsonl"))}
    updated, drops = replace_sets(prior, [task], [])
    assert len(drops) == 4
    assert all(len(updated[key]) == len(prior[key]) for key in prior)
    assert all(row["difficulty"] != task for rows in updated.values() for row in rows)
    assert any(row["difficulty"] == FAMILIES[task] for row in updated["heldout"])
    assert (updated, drops) == replace_sets(prior, [task], [])


def test_stability_and_cap_neutral_metrics(tmp_path):
    evaluation_path = tmp_path / "items"
    raw_one = tmp_path / "c1"
    raw_eight = tmp_path / "c8"
    write_rows(evaluation_path, [{"id": "a"}, {"id": "b"}])
    base = [{"id": "a", "completion": {"content": "1", "finish_reason": "stop"}},
            {"id": "b", "completion": {"content": "2", "finish_reason": "length"}}]
    variant = [base[0], {"id": "b", "completion": {"content": "2", "finish_reason": "stop"}}]
    write_rows(raw_one, base)
    write_rows(raw_eight, list(reversed(variant)))
    assert evaluation.stability(evaluation_path, raw_one, raw_eight)["changed_ids"] == ["b"]
    grades = [[{"id": row["id"], "outcome": row["completion"]["finish_reason"],
                "correct": row["completion"]["finish_reason"] == "stop"} for row in arm]
              for arm in (base, variant)]
    result = evaluation.paired_report(*grades)
    assert result["delta"] == 0.5
    assert result["base_cap_hits"] == 1 and result["variant_cap_hits"] == 0
    assert result["jointly_uncapped"]["n"] == 1 and result["jointly_uncapped"]["delta"] == 0


def test_gate2_summary_counts_throughput_and_samples(tmp_path):
    from loop_data.gate2 import generated_tokens, read_timing, summary

    def raw_row(bucket, index, finish="stop"):
        return {"id": f"{bucket}:{index:03d}", "think": index % 2 == 1, "split": "train", "bucket": bucket,
                "difficulty": "EASY", "source": {"repo": f"repo-{bucket}"}, "run_fingerprint": "m350",
                "check": {"kind": "code", "cases": [["1\n", "1\n"], ["2\n", "2\n"]]} if bucket == "code"
                else {"kind": "math", "answer": "1"},
                "completion": {"finish_reason": finish, "completion_tokens": 100, "reasoning": "x" * 300}}

    raw = tmp_path / "raw.jsonl"
    rows = [raw_row(b, i, "length" if b == "math" and i == 0 else "stop") for b in ("math", "code") for i in range(4)]
    write_rows(raw, rows)
    kept = [row for row in rows if row["completion"]["finish_reason"] == "stop"]
    verified = tmp_path / "verified.jsonl"
    write_rows(verified, [{"id": r["id"], "split": "train", "bucket": r["bucket"], "think": r["think"],
                           "difficulty": "EASY", "source": r["source"],
                           "messages": [{"role": "user", "content": "Q " + r["id"]}],
                           "answer": "A " * 400, "reasoning": "T" if r["think"] else ""} for r in kept])
    shards = tmp_path / "shards"
    write_rows(shards / "train.jsonl", [{"id": r["id"], "think": r["think"], "split": "train", "length": 500}
                                        for r in kept])
    (shards / "manifest.json").write_text(json.dumps({"files": ["train.jsonl"], "teacher": {"run_fingerprint": "m350"}}))
    report = tmp_path / "verify.json"
    report.write_text(json.dumps({"counts": {"kept_math": 3, "kept_code": 4, "length": 1}, "attrition": {}}))
    timing = tmp_path / "timing.tsv"
    assert generated_tokens(raw) == 800
    timing.write_text(f"batch-01 1000 1100 400\nbatch-02 2000 2300 {generated_tokens(raw)}\n")
    assert [round(b["tok_s"]) for b in read_timing(timing)] == [4, 1]

    text, data = summary(raw, verified, shards, report, timing, chars=50)
    assert data["groups"]["all"]["kept"] == 7 and not data["pilot_rows_met"]
    assert "Kept train rows: **7** of 8" in text and "| math | 1/2 | 2/2 | 42.9% |" in text
    assert "| batch-02 | 5.0 min | 400 | 1 |" in text and "remaining 2593 rows" in text
    assert "### code / direct — `code:000` (repo-code, EASY, 2 tests)" in text
    assert "### math / direct — `math:002`" in text and "more chars]" in text
    assert "## Truncated examples" in text and "`math:000` math/direct" in text


def test_calibration_reweights_to_heldout_and_names_the_exact_swap(tmp_path):
    from loop_data.calibrate import calibrate, refreeze_command

    heldout = tmp_path / "heldout.jsonl"
    write_rows(heldout, [{"id": f"{b}{d}{i}", "bucket": b, "difficulty": d}
                         for b, d, n in (("math", "Level 5", 60), ("reasoning", "navigate", 20),
                                         ("reasoning", "formal_fallacies", 20)) for i in range(n)])

    def graded(navigate_correct):
        rows = [{"id": f"m{i}", "bucket": "math", "difficulty": "Level 5", "correct": i < 6,
                 "outcome": "correct" if i < 6 else ("length" if i == 7 else "wrong")} for i in range(8)]
        rows += [{"id": f"n{i}", "bucket": "reasoning", "difficulty": "navigate", "correct": i < navigate_correct,
                  "outcome": "correct" if i < navigate_correct else "unparsed"} for i in range(8)]
        rows += [{"id": f"f{i}", "bucket": "reasoning", "difficulty": "formal_fallacies", "correct": True,
                  "outcome": "correct"} for i in range(8)]
        path = tmp_path / f"graded-{navigate_correct}.jsonl"
        write_rows(path, rows)
        return path

    high = calibrate(graded(8), heldout)
    # 0.6 * 0.75 + 0.2 * 1 + 0.2 * 1 = 0.85; formal_fallacies is saturated but has no replacement.
    assert high["baseline_reweighted"] == 0.85 and high["decision"] == "swap"
    assert high["swap_families"] == ["navigate"]
    assert high["saturated_without_replacement"] == ["formal_fallacies"]
    assert high["projected_reweighted_if_swapped_at_50pct"] == 0.75
    assert high["cap_hits"] == 1 and high["unparsed"] == 0
    low = calibrate(graded(6), heldout, ceiling=0.9)
    assert low["decision"] == "keep_v1" and low["swap_families"] == [] and low["unparsed"] == 2
    command = refreeze_command(["navigate"], Path("/o/v1"), Path("/o/v2"), Path("tok"), [Path("/o/m2.jsonl")])
    assert command.endswith("--family navigate --pool-cache .cache/data/sources --tokenizer-dir tok "
                            "--exclude /o/m2.jsonl")
    missing = tmp_path / "missing.jsonl"
    write_rows(missing, [{"id": "x", "bucket": "code", "difficulty": "EASY"}])
    with pytest.raises(ValueError, match="no items"):
        calibrate(graded(8), missing)


def test_quota_selection_does_not_push_the_scarce_bucket_to_the_tail():
    from collections import Counter
    from loop_data.pool import balance_pilot

    # Code is scarce (binding quota); the others are abundant, as in the real sources.
    supply = {"math": 12_000, "code": 2_500, "science": 6_000, "chat": 7_000}
    rows = [{"id": digest(f"{bucket}:{index}"), "split": "train", "bucket": bucket,
             "source": {"repo": bucket}, "difficulty": "x"}
            for bucket, n in supply.items() for index in range(n)]
    blocked = Counter()
    emitted = balance_pilot(rows, blocked)
    order_pool(emitted)
    total = Counter(row["bucket"] for row in emitted)
    assert total["code"] == 2_500 and blocked["math", "mix_reserve"] > 0
    for n in (500, 2_000, 4_000):
        prefix = Counter(row["bucket"] for row in emitted[:n])
        for bucket, count in total.items():
            assert abs(prefix[bucket] / n - count / len(emitted)) < (.05 if n == 500 else .03), (n, bucket)
    tail = Counter(row["bucket"] for row in emitted[-2_000:])
    assert abs(tail["code"] / 2_000 - total["code"] / len(emitted)) < .03
