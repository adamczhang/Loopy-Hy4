# Hy4 T=1 distillation data runbook

Use the project's prepared data worktree. The commands assume Ubuntu, collector Python
3.13 and system Python 3.14 for the sandbox, and a root URL ending before `/v1`. The code judge needs bubblewrap,
unprivileged user namespaces and `prlimit`. Run the CPU preparation before
starting the GPU phase.

```bash
set -euo pipefail
findmnt /run/media/adam-zhang/LAB
cd /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/data
export UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_DOWNLOADS=never
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r loop_data/requirements.txt
py="$PWD/.venv/bin/python"
root="$PWD/.cache/data"
tok="$root/hy4-tokenizer"
mkdir -p "$tok"
revision=1e3e4005da28b6ef7f53c1298b09c8e00bfc659e
for asset in tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl --fail --silent --show-error --location --max-filesize 12000000 --max-time 60 \
    "https://huggingface.co/tencent/Hy4-flash/resolve/$revision/$asset" -o "$tok/$asset.tmp"
  mv "$tok/$asset.tmp" "$tok/$asset"
done
"$py" -c 'from loop_data.verify import Sandbox; Sandbox()'
timeout 115s "$py" -m pytest -q --basetemp="$root/pytest" loop_data/tests
```

Export the evaluation and probe prompts and BetterBench inputs to the two
indicated JSONL lists, using one `{"prompt":"original question text"}` per row. Include `stem` separately when available.
Include all external evaluation items that will score the adapter. The
builder excludes exact matches, 13-word overlaps and fuzzy short-stem matches. Use
`profile=full` for the later 15M-token run.

```bash
profile=pilot
job="$root/$profile"
mkdir -p "$job"
"$py" -m loop_data pool --download --cache "$root/sources" --profile "$profile" \
  --exclude "$root/eval-prompts.jsonl" --exclude "$root/betterbench-prompts.jsonl" \
  --output "$job/pool.jsonl" | tee "$job/pool-counts.json"
```

The pool manifest records the pinned source revisions, split paths, licences
and observed counts. Keep it with the shards and retain upstream source
attribution on any redistribution. Review the [Tencent Hy licence](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/LICENSE) before
publishing the responses or adapter.

## Start the approved GPU lane

The PM supplies the server launch command, model alias and serving-settings
label. Run the u3 base with the adapter and loop disabled so every response is
from T=1. Provide at least 16 concurrent request slots and a context of at
least 2,048 tokens. Start with 16 HTTP clients and keep the client count at or below the configured server slots. Use Radiance's default
reasoning parser that returns `reasoning_content`.

```bash
# PM: fill in the approved Radiance start command for this container.
u3=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad
findmnt /run/media/adam-zhang/SERVE
test -r "$u3"
# <RADIANCE U3 START COMMAND: T=1, 16 slots, PM-approved serving settings>

endpoint=http://127.0.0.1:8000
model=hy4-flash-u3   # replace with /v1/models ID
teacher=hy4-u3-t1-v1 # immutable label for container and server settings
n=16
"$py" -m loop_data preflight --pool "$job/pool.jsonl" --tokenizer-dir "$tok" \
  --base-url "$endpoint" --model "$model" --samples 100
```

This compares rendered text, exact token IDs and the chat route's actual
prompt count in both reasoning modes. Stop on a mismatch and align the
tokenizer or serving template with the PM before calling the generation route.

```bash
collect=("$py" -m loop_data collect --profile hy4 --tokenizer-dir "$tok"
  --pool "$job/pool.jsonl" --journal "$job/teacher.sqlite3" --output "$job/raw.jsonl"
  --base-url "$endpoint/v1" --model "$model" --teacher "$teacher"
  --clients "$n" --max-tokens 1800 --timeout 600 --attempts 3)

time "${collect[@]}" --split train --max-new 400
```

The pool targets 50% direct and 50% thinking. Collection uses Tencent's
recommended temperature 0.9 and top-p 1.0 for both and requests
`return_token_ids` from Radiance. Check the sample for expected thinking
versus direct responses, completion rate, and aggregate decode rate before
scaling. For an endpoint without this extension, use `--no-return-token-ids`
with a new journal. Verify and
tokenize the sample using the commands below with `snapshot=sample`, after
the GPU lane is released if the checks would overlap GPU work. Inspect
per-bucket active counts to choose the follow-on batch sizes. Rerun the same
collector array to resume. `--max-new` limits additional requests that
invocation. One process owns each journal. Retain the same model alias,
tokenizer files, pool, endpoint, serving label and request settings across
retries. Changing temperature, top-p, top-k, repetition penalty, seed or the
ID request requires a new journal.

```bash
# Example next batches; repeat with enough rows to reach measured token targets.
time "${collect[@]}" --split train --max-new 2000
time "${collect[@]}" --split heldout --split probe
# Example targeted top-up for a small audit group.
time "${collect[@]}" --split train --bucket math --difficulty math_competition_style \
  --mode think --max-new 60
```

Use the PM's server stop procedure when this collection batch is complete.
The collector flushes results as they arrive and publishes raw JSONL on a
normal exit or handled error. A terminal failure saves its error and remains
skipped after resume. Eight consecutive request failures pause collection
after the in-flight batch drains. If interrupted during a request, its outcome
may be unknown. Resume to retry uncheckpointed IDs and re-export the journal.

## Verify, shard and hand off

```bash
# Use sample after the first batch; choose a fresh snapshot name on each pass.
snapshot=v1
"$py" -m loop_data verify --input "$job/raw.jsonl" --output "$job/$snapshot.verified.jsonl" \
  --test-timeout 2 | tee "$job/$snapshot.verify-counts.json"
"$py" -m loop_data tokenize --profile hy4 --tokenizer-dir "$tok" \
  --input "$job/$snapshot.verified.jsonl" --output-dir "$job/$snapshot.shards" \
  | tee "$job/$snapshot.shard-counts.json"
"$py" - "$job/$snapshot.shards/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
for split, active in manifest["active_tokens"].items():
    print(split, sum(active.values()), active)
PY
cat "$job/$snapshot.shards"/train-*.jsonl > "$job/$snapshot.train.jsonl"
```

For the trainer's single-file entry point, supply
`$job/$snapshot.train.jsonl` to `--data`. Keep `manifest.json` beside the
shards. Check its tokenizer hashes and sequence length against the trainer
config, verify that its stop ID appears in `loss.stop_ids`, and match its
thinking marker IDs to `think_token_ids` for Hy4. Keep the held-out and probe shards separate. Chat is retention with an all-zero CE
mask. Report all bucket yields after verification and tokenization. The
target is about 5M active training tokens and 150k held-out for the pilot, or
15M unique active training tokens for the later full run. Padding is excluded
from these counts. The probe uses disjoint prompts for paired T=1/T=2 testing.

For the warm-ups, build a separate job directory and use the same collect,
verify and tokenize commands with their own model aliases, T=1 endpoints,
teacher labels and tokenizer profiles. The tokenizer directories are local.

```bash
hf=/run/media/adam-zhang/SERVE/models/hf
# Qwen profile: qwen
qwen_tokenizer="$hf/Qwen/Qwen2.5-0.5B-Instruct"
# Moonlight profile: moonlight
moonlight_tokenizer="$hf/moonshotai/Moonlight-16B-A3B-Instruct"
```

## Duration, disk and stop rule

At 700 decoded tokens/s across 16 clients, with 80% of active tokens coming
from responses and 50% retention after all filters, budget roughly 3.2 hours
of GPU decode for 5M active pilot tokens and 9.5 hours for 15M full, plus
prefill, held-out/probe generation and retries. CPU code verification is
serial and depends on the number and runtime of unit cases. Estimate it from
the initial batch before scaling. The pinned pool downloads are 923.0 MB
and Hy4 tokenizer files total 9.4 MB. Reserve at least 3 GB locally for the
pilot or 6 GB for full to account for checkpoints, JSONL, shards and the
environment. The later FP8 model and prelude cache have separate disk needs.

Stop when the active-token targets are reached or the approved GPU time is
used up. Pause for the PM if the sample suggests under 30% passing after
verification and length checks, fewer than 500 aggregate decoded tokens/s,
or a projected total below the active-token target. The 1,025 eligible code
prompts before decontamination make a 25% code share unlikely. Confirm the
sample's bucket mix with the PM before scaling.

Check `attrition` in the verification report for per-source, per-difficulty
and per-bucket rates, split into `direct` and `think`. Pause if the overall
drop rate differs by **25 percentage points** or the length-stop rate differs
by **20 points** between thinking modes in the same bucket, between difficulty
groups within math or within code, or between the two code sources. Use at
least 30 attempted rows per compared group. Collect a small targeted top-up
if a group is under that minimum before interpreting its rate. Review trace
p50/p90/p95, with token counts from the endpoint where available and character
counts explicitly labeled otherwise. Also check final attrition and the
`completion_ids` summary in the shard manifest. Investigate substantial
fallback count mismatches or missing traces before scaling.

Stop on eight consecutive request failures, an isolation/preflight failure,
a tokenizer mismatch or any drive at 81°C or above. Keep the journal and counts
so the PM can resume without repeating checkpointed requests.
