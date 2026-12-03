#!/usr/bin/env bash
# PM: re-derive TP2 Gate S acceptance with the fixed spec-metrics (tp4-gates copy) into gpu-fixed/, then re-run the verdict.
# The original gpu/ is left untouched. The bug: delta() read labelled counters as 0, so every acceptance was None.
set -euo pipefail
H=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out
SRC=$H/loop-spec/gpu; DST=$H/loop-spec/gpu-fixed; FIX=$H/tp4-gates/scripts/spec-metrics.py
rm -rf "$DST"; cp -a "$SRC" "$DST"
python3 -I - "$DST" "$FIX" <<'PY'
import json, subprocess, sys
from pathlib import Path
dst, fix = Path(sys.argv[1]), sys.argv[2]
n = 0
for case in sorted(p for p in dst.iterdir() if p.is_dir() and (p / "spec-metrics.jsonl").exists()):
    log = case / "steps.log"
    out = []
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except Exception:
            out.append(line); continue
        if isinstance(row, dict) and "from" in row and "to" in row and "draft_tokens" in row:
            line = subprocess.run(["python3", "-I", fix, "delta", str(case), row["from"], row["to"]],
                                  capture_output=True, text=True, check=True).stdout.strip()
            n += 1
        out.append(line)
    log.write_text("\n".join(out) + "\n")
print(f"re-derived {n} delta rows")
PY
python3 -I $H/loop-spec/scripts/verdict-spec.py "$DST" | tee "$DST/verdict.txt" | tail -25
