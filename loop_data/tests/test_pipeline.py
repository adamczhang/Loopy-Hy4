import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from loop_data import pool
from loop_data.__main__ import build_parser, run
from loop_data.collect import fake_endpoint
from loop_data.jsonl import read_rows, write_rows
from loop_data.shards import Codec
from loop_data.verify import Sandbox, checked_row, math_match, mc_match


def cli(*args):
    return run(build_parser().parse_args([str(arg) for arg in args]))


def example(prompt_id, bucket="math", split="train", think=False):
    checks = {
        "math": {"kind": "math", "answer": "42"},
        "science": {"kind": "mc", "answer": "B"},
        "chat": {"kind": "retention"},
        "code": {"kind": "code", "cases": [("6 7", "42"), ("3 2", "6")]},
    }
    return {
        "id": prompt_id, "messages": [{"role": "user", "content": prompt_id}],
        "bucket": bucket, "split": split, "think": think, "check": checks[bucket],
        "source": {"repo": "fixture", "license": "MIT"},
    }


@pytest.fixture
def mini_tokenizer(tmp_path):
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    vocab = {word: index for index, word in enumerate(
        ("[UNK]", "[PAD]", "[EOS]", "user:", "assistant:", "Final", "answer:", "42")
    )}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.add_special_tokens(["[EOS]", "[PAD]"])
    tokenizer.save(str(directory / "tokenizer.json"))
    template = ("{% for m in messages %}{{ m.role }}: {{ m.content }} "
                "{% if m.role == 'assistant' %}[EOS]{% endif %}{% endfor %}"
                "{% if add_generation_prompt %}assistant: {% endif %}")
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "chat_template": template, "bos_token": None, "eos_token": "[EOS]", "pad_token": "[PAD]",
    }))
    return directory


@pytest.fixture
def study(tmp_path, mini_tokenizer):
    prompt_file = tmp_path / "pool.jsonl"
    output = tmp_path / "raw.jsonl"
    journal = tmp_path / "teacher.sqlite3"
    verified = tmp_path / "verified.jsonl"
    write_rows(prompt_file, [
        example("01-math"), example("02-chat", bucket="chat"),
        example("03-heldout", split="heldout"), example("04-probe", split="probe"),
    ])
    collect = ("collect", "--pool", prompt_file, "--output", output, "--journal", journal,
               "--teacher", "fixture-v1", "--profile", "qwen", "--model", "fixture",
               "--clients", "2", "--tokenizer-dir", mini_tokenizer)
    return prompt_file, output, verified, journal, collect


def test_dry_run_resume_to_fixed_shards(study, mini_tokenizer, tmp_path):
    _, raw, kept, _, collect = study
    assert cli(*collect, "--dry-run", "--max-new", 2) == {"previous": 0, "new": 2, "failed": 0}
    assert cli(*collect, "--dry-run") == {"previous": 2, "new": 2, "failed": 0}
    assert cli(*collect, "--dry-run") == {"previous": 4, "new": 0, "failed": 0}
    with pytest.raises(ValueError, match="settings differ"):
        cli(*collect, "--dry-run", "--max-tokens", 30)
    with pytest.raises(ValueError, match="settings differ"):
        cli(*collect, "--dry-run", "--temperature", 1.0)
    with pytest.raises(ValueError, match="settings differ"):
        cli(*collect, "--dry-run", "--seed", 123)
    with pytest.raises(ValueError, match="Dry-run"):
        cli("verify", "--input", raw, "--output", kept)
    assert not kept.exists()
    report = cli("verify", "--input", raw, "--output", kept, "--allow-dry-run")
    assert report["counts"] == {"kept_math": 3, "kept_retention": 1}
    assert report["attrition"]["source"]["fixture"]["direct"]["rows"] == 4
    shards = tmp_path / "shards"
    manifest = cli("tokenize", "--input", kept, "--output-dir", shards, "--profile", "qwen",
                   "--tokenizer-dir", mini_tokenizer, "--rows-per-shard", 1, "--allow-dry-run")
    assert manifest["files"] == ["heldout-00000.jsonl", "probe-00000.jsonl",
                                 "train-00000.jsonl", "train-00001.jsonl"]
    math_doc, chat_doc = [next(read_rows(shards / f"train-0000{i}.jsonl")) for i in (0, 1)]
    for doc in (math_doc, chat_doc):
        start, stop = doc["teacher_span"]
        assert len(doc["ids"]) == len(doc["loss_mask"]) == 2048
        assert start == doc["prompt_len"] and stop == doc["length"]
        assert doc["ids"][stop - 1] == 2
        assert all(token == 1 for token in doc["ids"][stop:])
        assert not any(doc["loss_mask"][stop:])
    assert math_doc["completion_id_source"] == "retokenized"
    assert manifest["teacher"]["request"]["top_k"] == 20
    assert manifest["stop_id"] == 2
    assert len(manifest["tokenizer_fingerprint"]) == len(manifest["teacher"]["run_fingerprint"]) == 64
    assert {"path": "train-00000.jsonl", "split": "train", "rows": 1,
            "active_tokens": math_doc["length"]} in manifest["shards"]
    assert sum(math_doc["loss_mask"]) == math_doc["length"] - math_doc["prompt_len"]
    assert sum(chat_doc["loss_mask"]) == 0
    assert manifest["active_tokens"]["train"] == {
        "math": math_doc["length"], "chat": chat_doc["length"],
    }


def test_retry_and_resume_after_failed_request(study):
    _, raw, _, _, collect = study
    requests = []
    lock = Lock()
    fail = True

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["temperature"] == 0.7
            assert payload["top_p"] == 0.8
            assert payload["top_k"] == 20
            assert payload["repetition_penalty"] == 1.1
            prompt = payload["messages"][-1]["content"]
            with lock:
                requests.append(prompt)
                attempt = requests.count(prompt)
            if prompt == "01-math" and attempt == 1:
                self.send_error(429)
                return
            if prompt == "01-math" and attempt == 2:
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"{")
                return
            if prompt == "03-heldout" and fail:
                self.send_error(400)
                return
            answer = {"choices": [{"finish_reason": "stop", "token_ids": [7, 0, 7, 2],
                                   "message": {"content": "Final answer: 42"}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

    with fake_endpoint(Stub) as url:
        flags = ("--base-url", url.rsplit("/", 1)[0])
        assert cli(*collect, *flags) == {"previous": 0, "new": 4, "failed": 1}
        before = {row["id"]: row["completion"] for row in read_rows(raw)}
        assert before["03-heldout"] == {"finish_reason": "request_error",
                                       "error": "Chat completion failed with HTTP 400"}
        assert before["01-math"]["token_ids"] == [7, 0, 7, 2]
        fail = False
        assert cli(*collect, *flags) == {"previous": 4, "new": 0, "failed": 0}
    assert requests.count("03-heldout") == 1
    assert sorted(row["id"] for row in read_rows(raw)) == [
        "01-math", "02-chat", "03-heldout", "04-probe",
    ]
    assert requests.count("01-math") == 3
    assert requests.count("02-chat") == 1


@pytest.mark.parametrize(("candidate", "reference", "expected"), [
    ("Rationale.\nFinal answer: \\boxed{\\frac{3}{4}}.", "0.75", True),
    ("Final answer: 6.02e2", "602", True),
    ("Final answer: 1 2", "12", False),
    ("Final answer: 1/0", "1", False),
    ("The answer is 84.\nFinal answer: 42", "84", False),
    ("Final answer: 75%", "3/4", False),
    ("Final answer: 0.5", "50%", False),
    (r"Final answer: \(0.75\)", "3/4", True),
    (r"Thus the value is \boxed{\frac{3}{4}}.", "3/4", True),
])
def test_math_forms(candidate, reference, expected):
    assert math_match(candidate, reference) is expected


def test_mc_choice():
    assert mc_match("Reasoning\nFinal answer: (B).", "B")
    assert not mc_match("Final answer: B or D", "B")


@pytest.mark.parametrize(("completion", "reason"), [
    ({"finish_reason": "length", "content": "Final answer: 42"}, "length"),
    ({"finish_reason": "stop", "content": ""}, "invalid_format"),
    ({"finish_reason": "stop", "content": "42", "refusal": True}, "invalid_format"),
    ({"finish_reason": "stop", "content": "42", "reasoning": "unexpected"}, "invalid_format"),
])
def test_format_rejection(completion, reason):
    row = {**example("direct"), "completion": completion}
    assert checked_row(row, None) == (None, reason)


def test_sandbox_tests_timeout_and_isolation(tmp_path):
    sandbox = Sandbox(timeout=0.5)
    code = "```python\nprint(__import__('math').prod(map(int, input().split())))\n```"
    assert sandbox.check(code, [("4 3", "12"), ("9 3", "27")])
    assert not sandbox.check(code, [("4 3", "7")])
    assert not sandbox.run("while True: pass", "", "")
    assert not sandbox.run("open('/write-test', 'w').close()", "", "")
    assert not sandbox.run("print('1 2')", "", "1\n2")
    host_file = tmp_path / "host-secret"
    host_file.write_text("outside")
    assert sandbox.run(f"from pathlib import Path\nprint(Path({str(host_file)!r}).exists())", "", "False")


def test_pool_normalization_and_exclusions(tmp_path, monkeypatch):
    blocked_text = ("one two three four five six seven eight nine ten eleven twelve thirteen")
    rows = {
        "math": [
            {"problem": "Six times seven?", "expected_answer": "42", "problem_source": "gsm8k"},
            {"problem": " six  TIMES seven? ", "expected_answer": "42", "problem_source": "gsm8k"},
            {"problem": "Overlap " + blocked_text, "expected_answer": "1", "problem_source": "math"},
            {"problem": "No answer", "expected_answer": "", "problem_source": "math"},
        ],
        "code": [
            {"question": "Compute a product.", "starter_code": "", "picture_num": 0,
             "source": "fixture", "url": "https://example.com/task",
             "input_output": json.dumps({"inputs": ["6 7", "2 2"], "outputs": ["42", "4"]})},
        ],
        "science": [
            {"id": "blocked-stem", "question": "What do plants need to thrive?", "answerKey": "A",
             "choices": [{"label": "A", "text": "Water"}, {"label": "B", "text": "Oil"}]},
            {"id": "science-01", "question": "Which is correct?", "answerKey": "A",
             "choices": [{"label": "A", "text": "First"}, {"label": "B", "text": "Second"}]},
        ],
        "chat": [
            {"messages": [{"role": "user", "content": "Hello there"},
                          {"role": "assistant", "content": "Discard upstream assistant reply"}]},
        ],
    }
    fixtures = {}
    for bucket, sources in pool.SOURCES.items():
        source = sources[0]
        filename = "fixture.parquet"
        destination = pool.source_path(tmp_path, bucket, filename)
        destination.parent.mkdir()
        pq.write_table(pa.Table.from_pylist(rows[bucket]), destination)
        fixtures[bucket] = (pool.Source(
            source.repo, source.revision, source.license, source.split, source.columns,
            ((filename, destination.stat().st_size),),
        ),)
    apps = pool.SOURCES["code"][1]
    apps_file = pool.source_path(tmp_path, "code", "train.jsonl")
    write_rows(apps_file, [{
        "problem_id": 1, "question": "Compute a sum.", "starter_code": "",
        "url": "https://example.com/another-task",
        "input_output": json.dumps({"inputs": ["2 3", "7 8"], "outputs": ["5", "15"]}),
    }])
    fixtures["code"] += (pool.Source(
        apps.repo, apps.revision, apps.license, apps.split, apps.columns,
        (("train.jsonl", apps_file.stat().st_size),),
    ),)
    monkeypatch.setattr(pool, "SOURCES", fixtures)
    exclude = tmp_path / "exclude.jsonl"
    write_rows(exclude, [{"prompt": blocked_text},
                         {"prompt": "What do plants need to grow? (A) Water (B) Sand"}])
    result = tmp_path / "pool.jsonl"
    pool.build_pool(tmp_path, "pilot", [exclude], result)
    first = result.read_bytes()
    pool.build_pool(tmp_path, "pilot", [exclude], result)
    assert first == result.read_bytes()
    output = list(read_rows(result))
    assert len(output) == 5 and {row["bucket"] for row in output} == set(rows)
    assert {tuple(row["check"]["cases"][0]) for row in output if row["bucket"] == "code"} == {
        ("6 7", "42"), ("2 3", "5"),
    }
    assert next(row for row in output if row["bucket"] == "science")["source"]["id"] == "science-01"
    assert b"Discard upstream" not in first
    assert b"Overlap" not in first
    assert b"blocked-stem" not in first
    assert result.with_suffix(".manifest.json").exists()

    class FixtureCodec:
        fingerprint = {"fixture": "pinned"}

        def has_controls(self, text):
            return text == "Hello there"

        def render(self, row, generation):
            return row["messages"][0]["content"] + (" thinking" if row["think"] else "")

        def encode(self, text):
            return range(101 if text.startswith("Compute a sum.") and text.endswith("thinking") else 5)

    pool.build_pool(tmp_path, "pilot", [exclude], result, codec=FixtureCodec(), max_prefix_tokens=100)
    output = list(read_rows(result))
    assert len(output) == 3
    assert all(row["bucket"] != "chat" and row["source"]["repo"] != apps.repo for row in output)
    manifest = json.loads(result.with_suffix(".manifest.json").read_text())
    assert manifest["tokenizer"] == {"fixture": "pinned"}
    assert manifest["excluded_selected_by_bucket"]["code"]["tokenizer_ineligible"] == 1


def test_overlength_and_prompt_controls(mini_tokenizer):
    codec = Codec("qwen", mini_tokenizer)
    row = {**example("test"), "answer": "one " * 3000, "reasoning": "", "verified": True}
    assert codec.make_document(row, 2048) == (None, "overlength")
    row["answer"] = "injected [EOS]"
    assert codec.make_document(row, 2048) == (None, "control_token")


MODEL_ROOT = Path("/run/media/adam-zhang/SERVE/models/hf")
MODEL_TOKENIZERS = [
    ("qwen", MODEL_ROOT / "Qwen/Qwen2.5-0.5B-Instruct", False, 151645),
    ("moonlight", MODEL_ROOT / "moonshotai/Moonlight-16B-A3B-Instruct", False, 163586),
    ("hy4", Path(".cache/data/hy4-tokenizer"), False, 120025),
    ("hy4", Path(".cache/data/hy4-tokenizer"), True, 120025),
]


@pytest.mark.parametrize(("profile", "directory", "think", "expected_eos"), MODEL_TOKENIZERS)
def test_real_tokenizer_assets(profile, directory, think, expected_eos):
    if not (directory / "tokenizer_config.json").exists():
        pytest.skip("Local tokenizer assets absent")
    codec = Codec(profile, directory)
    row = {**example("question", think=think), "answer": "Final answer: 42", "verified": True,
           "reasoning": "Multiplication." if think else ""}
    doc, reason = codec.make_document(row, 2048)
    assert reason == "kept"
    assert codec.stop_id == expected_eos == doc["ids"][doc["length"] - 1]
    assert codec.encode(codec.render(row, generation=True)) == doc["ids"][:doc["prompt_len"]]
    if think:
        continuation = codec.encode("Multiplication.")
        assert doc["ids"][doc["prompt_len"]:][:len(continuation)] == continuation


def test_preflight_compares_tokens_and_thinking_modes(mini_tokenizer, tmp_path):
    prompt_file = tmp_path / "prompts.jsonl"
    write_rows(prompt_file, [example("direct"), example("think", think=True)])
    codec = Codec("hy4", mini_tokenizer)
    modes = []
    mismatch = False

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                reply = {"tokens": codec.encode(body["content"])}
                if mismatch:
                    reply["tokens"][-1] = 0
            else:
                effort = body["chat_template_kwargs"]["reasoning_effort"]
                text = codec.render({"messages": body["messages"],
                                     "think": effort == "high"}, generation=True)
                if self.path == "/apply-template":
                    reply = {"prompt": text}
                    modes.append(effort)
                else:
                    assert self.path == "/v1/chat/completions/input_tokens"
                    reply = {"input_tokens": len(codec.encode(text))}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with fake_endpoint(Stub) as url:
        flags = ("preflight", "--pool", prompt_file, "--tokenizer-dir", mini_tokenizer,
                 "--base-url", url.split("/v1/")[0], "--model", "fixture", "--samples", 2)
        assert cli(*flags)["matched"] == 2
        assert modes == ["no_think", "high"]
        mismatch = True
        with pytest.raises(ValueError, match="token parity failed"):
            cli(*flags)


def test_stdlib_import_from_package_directory():
    package_dir = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-c", "import inspect, tokenize; assert hasattr(tokenize, 'open')"],
        cwd=package_dir,
        check=True,
    )


def test_emitted_ids_and_fallback_count(mini_tokenizer):
    codec = Codec("qwen", mini_tokenizer)
    row = {**example("test"), "answer": "Final answer: 42", "reasoning": "", "verified": True}
    row["completion_token_ids"] = [7, 0, 7, 2]
    doc, reason = codec.make_document(row, 2048)
    assert reason == "kept"
    assert doc["ids"][slice(*doc["teacher_span"])] == [7, 0, 7, 2]
    assert doc["completion_id_source"] == "emitted"
    assert not doc["appended_stop_id"]

    row["completion_token_ids"] = [7, 0, 7]
    doc, reason = codec.make_document(row, 2048)
    assert reason == "kept" and doc["appended_stop_id"]
    assert doc["ids"][slice(*doc["teacher_span"])] == [7, 0, 7, 2]

    row["completion_token_ids"] = [False, 2]
    assert codec.make_document(row, 2048) == (None, "invalid_emitted_ids")
    row["completion_token_ids"] = None
    row["completion_tokens"] = 100
    assert codec.make_document(row, 2048) == (None, "fallback_count_mismatch")


def test_attrition_by_mode_source_difficulty_and_trace_length():
    from loop_data.audit import Attrition

    row = {**example("thinking", think=True), "difficulty": "math_competition_style"}
    audit = Attrition()
    audit.add({**row, "completion": {"reasoning_tokens": 900}}, "length", kept=False)
    audit.add(row, "kept_think_without_trace", kept=True)
    audit.add({**row, "think": False}, "kept_math", kept=True)
    result = audit.report()
    for kind, name in (("source", "fixture"), ("difficulty", "math_competition_style"),
                       ("bucket", "math")):
        group = result[kind][name]
        assert group["think"]["truncation_rate"] == 0.5
        assert group["think"]["trace_tokens"]["p95"] == 900
        assert group["think"]["think_without_trace"] == 1
        assert group["direct"]["drop_rate"] == 0


def test_systemic_request_failure_checkpoints_terminal_rows(study):
    prompt_file, raw, _, _, collect = study
    write_rows(prompt_file, [example(f"prompt-{index:02d}") for index in range(20)])

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.send_error(400)

    with fake_endpoint(Stub) as url:
        flags = ("--base-url", url.rsplit("/", 1)[0], "--clients", 1)
        with pytest.raises(RuntimeError, match="8 consecutive request failures"):
            cli(*collect, *flags)
        before = list(read_rows(raw))
        assert len(before) == 8
        assert {row["completion"]["finish_reason"] for row in before} == {"request_error"}
        assert cli(*collect, *flags, "--max-new", 1) == {"new": 1, "failed": 1, "previous": 8}
        assert len(list(read_rows(raw))) == 9


def test_top_up_selectors_preserve_resume(study):
    prompt_file, _, _, _, collect = study
    write_rows(prompt_file, [
        {**example("first"), "difficulty": "easy"},
        {**example("second"), "difficulty": "hard"},
    ])
    assert cli(*collect, "--dry-run", "--source", "fixture", "--mode", "direct",
               "--difficulty", "hard") == {"new": 1, "failed": 0, "previous": 0}
    assert cli(*collect, "--dry-run") == {"new": 1, "failed": 0, "previous": 1}


def test_hy4_payload_uses_card_sampling_and_requests_ids(study, mini_tokenizer):
    prompt_file, raw, _, _, _ = study
    write_rows(prompt_file, [example("question", think=True)])
    payloads = []

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payloads.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = {"choices": [{"finish_reason": "stop", "token_ids": [5, 6, 7, 2],
                                  "message": {"content": "Final answer: 42"}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with fake_endpoint(Stub) as url:
        cli("collect", "--profile", "hy4", "--model", "fixture", "--teacher", "local",
            "--clients", 1, "--tokenizer-dir", mini_tokenizer, "--pool", prompt_file,
            "--base-url", url.rsplit("/", 1)[0], "--output", raw, "--journal", raw.with_suffix(".sqlite3"))
    request, = payloads
    assert request["temperature"] == 0.9 and request["top_p"] == 1.0
    assert request["top_k"] == request["min_p"] == 0
    assert request["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert request["return_token_ids"] is True
    assert next(read_rows(raw))["completion"]["token_ids"] == [5, 6, 7, 2]
