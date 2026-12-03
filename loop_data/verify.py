"""Conservative answer checks. Model-written Python is always isolated."""
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .audit import Attrition
from .jsonl import read_rows, write_rows

FENCE = re.compile(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```\s*", re.S | re.I)
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?"
MATH_WRAPPER = re.compile(r"^(?:\\boxed|\\fbox)\{(.*)\}$", re.S)
INLINE_THINK = re.compile(r"^\s*<think(?P<tag>:opensource)?>(?P<trace>.*?)</think(?P=tag)?>",
                          re.S)
RUNNER = """
import resource
import sys
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
source = open('/submission.py', encoding='utf-8').read()
sys.argv = ['/submission.py']
namespace = {'__name__': '__main__', '__file__': '/submission.py'}
exec(compile(source, '/submission.py', 'exec'), namespace)
"""


def final_text(content):
    last = content.strip().splitlines()[-1].strip() if content.strip() else ""
    last = re.sub(r"^(?:\*\*)?(?:final\s+)?answer\s*:(?:\*\*)?\s*|^####\s*", "", last,
                  flags=re.I).strip().rstrip(".").strip()
    # Permit explanatory text before a final boxed expression with nested braces.
    boxed = re.search(r"(?:\\boxed|\\fbox)\{", last)
    if boxed and last.endswith("}"):
        depth = 1
        for position in range(boxed.end(), len(last)):
            depth += (last[position] == "{") - (last[position] == "}")
            if depth == 0:
                if position == len(last) - 1:
                    return last[boxed.start():]
                break
    return last


def math_text(value):
    value = unicodedata.normalize("NFKC", value).strip().strip("$").strip()
    if (value.startswith(r"\(") and value.endswith(r"\)")) or (
            value.startswith(r"\[") and value.endswith(r"\]")):
        value = value[2:-2].strip()
    value = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", value.replace("−", "-"))
    wrapped = MATH_WRAPPER.fullmatch(value)
    if wrapped:
        value = wrapped[1]
    value = re.sub(r"\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", r"\1/\2", value)
    value = re.sub(r"\s*([/+=,])\s*", r"\1", value)
    return " ".join(value.split())


def numeric(value):
    if len(value) > 100:
        return None
    try:
        if re.fullmatch(NUMBER, value):
            return Fraction(value.replace(",", ""))
        if re.fullmatch(r"[+-]?[0-9]+/[+-]?[0-9]+", value):
            numerator, denominator = value.split("/")
            return Fraction(int(numerator), int(denominator))
        if value.endswith("%") and re.fullmatch(NUMBER, value[:-1]):
            return Fraction(value[:-1].replace(",", "")) / 100
    except (ValueError, ZeroDivisionError):
        return None
    return None


def math_match(content, reference):
    candidate = math_text(final_text(content))
    expected = math_text(reference)
    if not candidate:
        return False
    if candidate == expected:
        return True
    if candidate.endswith("%") != expected.endswith("%"):
        return False
    number = numeric(candidate)
    return number is not None and number == numeric(expected)


def mc_match(content, reference):
    answer = math_text(final_text(content))
    match = re.fullmatch(r"([A-H])|\(([A-H])\)", answer, re.I)
    return match is not None and (match[1] or match[2]).upper() == reference


def output_lines(text):
    return [line.split() for line in text.strip().splitlines()]


class Sandbox:
    def __init__(self, timeout=2.0, *, wall_timeout=None):
        bwrap = shutil.which("bwrap")
        prlimit = shutil.which("prlimit")
        python = Path("/usr/bin/python3").resolve()
        if not bwrap or not prlimit or not python.is_file():
            raise RuntimeError("Python code checks require bubblewrap, prlimit and /usr/bin/python3")
        self.timeout = wall_timeout if wall_timeout is not None else timeout
        self.prefix = [
            prlimit, "--as=268435456", f"--cpu={math.ceil(timeout)}", "--fsize=262144", "--nofile=64", "--",
            bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--new-session", "--die-with-parent",
            "--cap-drop", "ALL", "--clearenv", "--setenv", "LC_ALL", "C.UTF-8",
            "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind-try", "/usr/lib64", "/usr/lib64",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", str(python), "/usr/bin/python3", "--dev", "/dev", "--remount-ro", "/dev", "--chdir", "/",
        ]
        # A temporary directory outside the namespace holds the test artifacts.
        # Only the submitted source is bind-mounted. Expected answers stay outside.
        if not self.run("print(42)", "", "42"):
            raise RuntimeError("Code sandbox preflight failed. Verify bubblewrap user namespaces.")

    def run(self, code, stdin, expected):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "submission.py"
            source.write_text(code, encoding="utf-8")
            with tempfile.TemporaryFile() as stdout:
                try:
                    result = subprocess.run(
                        self.prefix + ["--ro-bind", str(source), "/submission.py", "--remount-ro", "/", "--",
                                       "/usr/bin/python3", "-IB", "-c", RUNNER],
                        input=stdin.encode(), stdout=stdout, stderr=subprocess.DEVNULL,
                        timeout=self.timeout,
                    )
                except subprocess.TimeoutExpired:
                    return False
                if result.returncode != 0 or os.fstat(stdout.fileno()).st_size >= 262_144:
                    return False
                stdout.seek(0)
                try:
                    observed = stdout.read().decode("utf-8")
                except UnicodeDecodeError:
                    return False
                return output_lines(observed) == output_lines(expected)

    def check(self, content, cases):
        match = FENCE.fullmatch(content)
        return match is not None and bool(cases) and all(
            self.run(match[1], stdin, expected) for stdin, expected in cases
        )


def checked_row(row, sandbox):
    reply = row["completion"]
    if reply.get("finish_reason") != "stop":
        return None, reply.get("finish_reason") or "missing_finish_reason"
    content, trace = reply.get("content"), reply.get("reasoning", "")
    if (reply.get("tool_calls") or reply.get("refusal") or not isinstance(content, str)
            or not isinstance(trace, str) or len(content) + len(trace) > 50_000
            or "\x00" in content or "\x00" in trace):
        return None, "invalid_format"

    inline = INLINE_THINK.match(content)
    if inline:
        if trace:
            return None, "invalid_format"
        trace, content = inline["trace"], content[inline.end():]
    if (not content.strip() or re.search(r"</?think(?::opensource)?>", content + trace)
            or (trace and not row["think"])):
        return None, "invalid_format"

    check = row["check"]
    kind = check["kind"]
    if kind == "math":
        passed = math_match(content, check["answer"])
    elif kind == "mc":
        passed = mc_match(content, check["answer"])
    elif kind == "code":
        passed = sandbox.check(content, check["cases"])
    elif kind == "retention":
        passed = True
    else:
        raise ValueError(f"Unknown check kind {kind!r}")
    if not passed:
        return None, "failed_" + kind
    outcome = "kept_think_without_trace" if row["think"] and not trace else "kept_" + kind
    return {
        **{key: row[key] for key in ("id", "split", "bucket", "think", "messages",
                                      "source", "teacher", "model", "dry_run", "profile",
                                      "request", "run_fingerprint")},
        "difficulty": row.get("difficulty", "unrated"),
        "completion_token_ids": reply.get("token_ids"),
        "completion_tokens": reply.get("completion_tokens"),
        "answer": content,
        "reasoning": trace,
        "verified": kind != "retention",
    }, outcome


def verify(input_path, output, timeout, allow_dry_run):
    if input_path.resolve() == output.resolve():
        raise ValueError("Verification output must differ from completions")
    counts = Counter()
    audit = Attrition()
    sandbox = None

    def rows():
        nonlocal sandbox
        for row in read_rows(input_path):
            if row.get("evaluation"):
                raise ValueError("Frozen evaluation responses cannot be used for training")
            if row.get("dry_run") and not allow_dry_run:
                raise ValueError("Dry-run data requires --allow-dry-run")
            if (row["check"]["kind"] == "code" and row["completion"].get("finish_reason") == "stop"
                    and sandbox is None):
                sandbox = Sandbox(timeout)
            checked, reason = checked_row(row, sandbox)
            counts[reason] += 1
            audit.add(row, reason, checked is not None, checked["reasoning"] if checked else None)
            if checked is not None:
                yield checked

    write_rows(output, rows())
    return {"counts": dict(sorted(counts.items())), "attrition": audit.report()}
