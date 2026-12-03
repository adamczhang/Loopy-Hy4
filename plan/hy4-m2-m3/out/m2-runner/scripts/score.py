#!/usr/bin/env python3
"""Score M2 probe outputs. Usage:
  score.py grade RUN.jsonl            -> RUN.graded.jsonl (per item: ok, answer, flags) + summary line
  score.py selftest                   -> HumanEval canonical solutions must pass, a wrong one must fail
HumanEval code runs in bwrap (no network, read-only /usr, tmpfs) with a 10 s timeout."""
import json, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ITEMS = {x["id"]: x for x in map(json.loads, (HERE / "probes.jsonl").read_text().splitlines())}
NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def norm_num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def final_answer(text):
    m = re.findall(r"answer\s*[:：]\s*\**\s*(.+)", text, flags=re.I)
    return (m[-1].strip().strip("*").strip() if m else None)


def sandbox_run(program, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p.py").write_text(program)
        cmd = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
               "--ro-bind", d, "/w", "--chdir", "/w", "--unshare-all", "--die-with-parent", "--new-session",
               "prlimit", "--as=2000000000", "--cpu=10", "python3", "-I", "p.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5)
            return p.returncode == 0, (p.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def code_block(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return max(m, key=len), True
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.S)  # unterminated (length cap)
    return (m.group(1) if m else text), False


def degenerate(text, finish):
    flags = []
    if not text.strip():
        flags.append("empty")
    # long lines only (>= 20 chars): markdown rules, LaTeX brackets and short state lists repeat legitimately
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 20]
    if lines and len(lines) >= 6 and max(lines.count(l) for l in set(lines)) >= 4 and not text.count("```"):
        flags.append("repeat-lines")
    w = text.split()
    if len(w) >= 40:
        grams = [" ".join(w[i:i + 8]) for i in range(len(w) - 7)]
        top = max(grams.count(x) for x in set(grams))
        if top >= 4:
            flags.append("repeat-8gram")
    if finish == "length":
        flags.append("length-cap")
    return flags


def grade(it, rec):
    text, finish = rec.get("content", ""), rec.get("finish")
    if "error" in rec:
        return {"ok": False, "answer": None, "flags": ["request-error"]}
    flags = degenerate(text, finish)
    if it["kind"] == "code":
        code, closed = code_block(text)
        if not closed:
            flags.append("no-code-block")
        prog = it["code_prompt"] + "\n" + code + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
        ok, err = sandbox_run(prog)
        return {"ok": ok, "answer": None if ok else err.strip().splitlines()[-1:] or "", "flags": flags}
    ans = final_answer(text)
    if ans is None:
        flags.append("no-answer-line")
    gold = it["gold"]
    if it["kind"] == "math" or re.fullmatch(r"-?\d+", gold):
        if ans is not None:
            nums = re.findall(NUM, ans)
            got = norm_num(nums[0]) if nums else ans
        else:
            nums = re.findall(NUM, text)
            got = norm_num(nums[-1]) if nums else None
        return {"ok": got == norm_num(gold), "answer": got, "flags": flags}
    if re.fullmatch(r"\([A-Z]\)", gold):
        src = ans if ans is not None else text[-80:]
        m = re.findall(r"\(([A-R])\)", src) or re.findall(r"\b([A-R])\b", src)
        got = f"({m[0] if ans is not None else m[-1]})" if m else None
        return {"ok": got == gold, "answer": got, "flags": flags}
    src = ans if ans is not None else text[-40:]
    m = re.findall(r"\b(yes|no|true|false|valid|invalid)\b", src, flags=re.I)
    got = (m[0] if ans is not None else m[-1]).capitalize() if m else None
    return {"ok": got == gold.capitalize(), "answer": got, "flags": flags}


def main():
    if sys.argv[1] == "selftest":
        cache = HERE / ".cache" / "ds" / "openai__openai_humaneval__openai_humaneval__test.json"
        rows = {r["task_id"]: r for r in json.loads(cache.read_text())}
        bad = 0
        for it in ITEMS.values():
            if it["kind"] != "code":
                continue
            r = rows[it["id"]]
            good = {"content": "```python\n" + r["prompt"] + r["canonical_solution"] + "\n```", "finish": "stop"}
            wrong = {"content": "```python\ndef " + r["entry_point"] + "(*a, **k):\n    return None\n```", "finish": "stop"}
            g1, g2 = grade(it, good)["ok"], grade(it, wrong)["ok"]
            bad += (not g1) + g2
            if not g1 or g2:
                print("SELFTEST FAIL", it["id"], g1, g2)
        for it in ITEMS.values():
            if it["kind"] == "code":
                continue
            g = grade(it, {"content": f"blah\nAnswer: {it['gold']}", "finish": "stop"})
            bad += not g["ok"]
            if not g["ok"]:
                print("SELFTEST FAIL", it["id"], it["gold"], g)
        print("selftest", "PASS" if not bad else f"FAIL {bad}")
        return
    run = Path(sys.argv[2])
    recs = [json.loads(l) for l in run.read_text().splitlines() if l.strip()]
    out = []
    for rec in recs:
        g = grade(ITEMS[rec["id"]], rec)
        out.append({"id": rec["id"], "kind": ITEMS[rec["id"]]["kind"], **g,
                    "completion_tokens": rec.get("completion_tokens"), "finish": rec.get("finish")})
    run.with_suffix(".graded.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    ok = sum(x["ok"] for x in out)
    print(f"{run.name}: {ok}/{len(out)} correct; " + ", ".join(
        f"{k} {sum(x['ok'] for x in out if x['kind'] == k)}/{sum(x['kind'] == k for x in out)}"
        for k in ("math", "reasoning", "code")))


main()
