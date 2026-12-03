#!/usr/bin/env python3
"""hy4-loop (TP4 gates copy of loop-spec/scripts/spec-metrics.py, delta fixed for labelled counters): snapshot Radiance's speculation counters (stdlib only).

  spec-metrics.py snap OUT LABEL   append {label, counters} from /metrics to OUT/spec-metrics.jsonl
  spec-metrics.py delta OUT A B    print the acceptance between snapshots A and B as JSON

Counters: radiance:draft_tokens_total (drafts verified), radiance:draft_accepted_total (drafts
accepted), radiance:suffix_* (prompt lookup), and the gauge radiance:draft_acceptance_ratio.
Env: PORT (18381).
"""
import json, os, re, sys, urllib.request
from pathlib import Path

PORT = os.environ.get("PORT", "18381")
KEYS = re.compile(r"^(radiance:(?:draft|suffix)_[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def snap(out, label):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=60) as r:
        text = r.read().decode(errors="replace")
    counters = {}
    for line in text.splitlines():
        m = KEYS.match(line.strip())
        if m:
            counters[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    with open(Path(out) / "spec-metrics.jsonl", "a") as f:
        f.write(json.dumps({"label": label, "counters": counters}) + "\n")
    print(json.dumps({"label": label, "draft_tokens": counters.get("radiance:draft_tokens_total"),
                      "draft_accepted": counters.get("radiance:draft_accepted_total")}))


def delta(out, a, b):
    rows = {}
    for line in (Path(out) / "spec-metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[row["label"]] = row["counters"]
    x, y = rows[a], rows[b]
    # TP4 copy fix: the server labels every counter ({model_name=...,engine="N"}); the original looked the bare
    # names up and always read 0. Sum each counter over its labels (all engines, positions skipped: *_total only).
    d = {}
    for k in y:
        name = k.split("{")[0]
        if name.endswith("_total") and "position" not in k:
            d[name] = d.get(name, 0.0) + y[k] - x.get(k, 0.0)
    tok, acc = d.get("radiance:draft_tokens_total", 0.0), d.get("radiance:draft_accepted_total", 0.0)
    print(json.dumps({"from": a, "to": b, "draft_tokens": tok, "draft_accepted": acc,
                      "acceptance": round(acc / tok, 4) if tok else None,
                      "suffix_accepted": d.get("radiance:suffix_accepted_total"),
                      "suffix_rows": d.get("radiance:suffix_rows_total")}))


if __name__ == "__main__":
    if sys.argv[1] == "snap":
        snap(sys.argv[2], sys.argv[3])
    else:
        delta(sys.argv[2], sys.argv[3], sys.argv[4])
