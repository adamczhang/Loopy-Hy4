# Review: distillation-data pipeline, commit `4010a64` (branch `data`) · 2026-12-02

Reviewer: `review-data`. Desk review of `git show 4010a64`, cross-checked against the trainer at `0d07627`
(`trainer/src/loop_trainer/`). Code extracted to `out/review-data/src/` (no worktree edits).

**Test run:** `pytest data/tests` from the extracted copy, worktree venv (Python 3.13), `OMP_NUM_THREADS=8`:
**21 passed in 1.75 s**, including the real-tokenizer tests for Qwen2.5, Moonlight and Hy4 (Hy4 files in the worktree's
`.cache/data/hy4-tokenizer`). Extra probes (scratch script): sandbox isolation and math-normalisation cases, results below.

**Counts:** High 1 · Medium 6 · Low 8 · Info 4. No shard-format bug found; the mask/offset contract matches the trainer.

---

## High

### H1. Hy4 thinking mode at a 1,800-token cap with greedy decoding: low yield and a biased training set
`data/collect.py:46` (`"temperature": 0`), `data/__main__.py:54` (`--max-tokens 1800`), `data/pool.py:254`
(90 % of prompts `think=True`), `data/verify.py:137` (anything but `finish_reason == "stop"` is dropped).

- **Failure scenario:** with `reasoning_effort: high`, Hy4's traces for competition math and code routinely exceed
  1,800 tokens; greedy decoding in reasoning models also tends to fall into repetition loops that run to the cap. Those
  rows end with `finish_reason: "length"` and are dropped. The runbook's "under 30 % passing" gate catches a low *rate*,
  but not the *bias*: the survivors are the easy, short problems, so the adapter learns from a distribution skewed
  toward problems that need no extra depth, the opposite of what a loop adapter is for. GPU time spent on dropped
  generations is also lost.
- **Fix:** (a) use Hy4's recommended sampling (temperature/top-p from the model card) instead of greedy, at least for
  think mode, and put the sampling settings in the journal `config` (see M3); (b) in the sample run, log per-bucket
  `finish_reason=length` rates and trace-length percentiles, and report the length-truncation rate by bucket and think
  flag, not only the pass rate; (c) if truncation is high, either raise the share of direct (`no_think`) prompts for the
  2,048-token pilot, or prefer prompts with short expected traces (GSM8K-style OpenMath sources over MATH-level ones),
  and say so in the manifest. The 1,800/2,048 limits are the plan's; this needs a PM decision, not a code change alone.

## Medium

### M1. Modules named `tokenize.py` and `io.py` shadow the standard library; running from inside `data/` breaks
`data/tokenize.py`, `data/io.py` (package name `data` is also generic).

- **Verified:** `cd data && python -m pytest tests` fails at collection:
  `jinja2/filters.py → inspect → tokenize` resolves to `data/tokenize.py` →
  `ImportError: cannot import name 'getattr_static' from partially initialized module 'inspect'`.
  Any script, notebook or REPL started with `data/` as the working directory or on `sys.path` hits the same, because
  `linecache`, `inspect` and `traceback` all import `tokenize`. `io` is pre-imported at interpreter start, so it only
  bites in tools that clear `sys.modules` or in embedded interpreters, but it is the same hazard. A third-party
  package called `data` on `sys.path` would also be shadowed by or shadow this one.
- **Fix:** rename `tokenize.py` → `shards.py` (or `chat_tokens.py`), `io.py` → `jsonl.py`, and the package `data` →
  `loop_data` (keep the folder name if wanted, with a `pyproject.toml` that installs it as `loop_data`). Add a test that
  imports `inspect` after putting the package directory on `sys.path[0]`.

### M2. One deterministic failure blocks collection forever on resume ("poison prompt")
`data/collect.py:61-62, 83-84, 226-234`.

- **Failure scenario:** a prompt that reliably produces a non-retryable HTTP status (400 from a template or validation
  error, 413, 422), a 5xx three times in a row, or an HTTP-200 error body (`{"error": ...}` → `KeyError` → "Malformed")
  raises, and the whole run stops. On resume, `jobs()` yields pending prompts in pool order, so the same prompt is
  scheduled in the first batch again and the run stops again. The only way past it is hand-editing the journal.
- **Fix:** record per-prompt terminal failures in the journal (e.g. `save_result(..., {"finish_reason": "error",
  "error": "<status/class>"})`, which `verify` already drops), and abort only on *systemic* failure: N consecutive
  errors or an error rate above a threshold in the last K requests, or any transport/connection-refused error. Keep
  "stop on persistent HTTP errors" from the runbook by that rule.

### M3. Sampling settings are hard-coded and not part of the resume fingerprint
`data/collect.py:43-50` (payload), `data/collect.py:150-155` (journal `config`).

- **Failure scenario:** someone changes `temperature` (or adds `top_p`/`seed`, see H1) in code between a sample run and
  the full run, reusing the journal; the fingerprint is identical, so the run resumes and silently mixes greedy and
  sampled completions under one "teacher run". The shards' `teacher` label carries no sampling information either.
- **Fix:** make `temperature`, `top_p`, `top_k`, `seed` CLI/config values, include them (and the full payload template
  minus messages) in the journal `config` and in each saved row and the shard manifest's `teacher`.

### M4. The training sequence is re-tokenised text, not the tokens the teacher emitted
`data/collect.py:75-82` (only `content`/`reasoning` strings saved), `data/tokenize.py:118-125`.

- **Failure scenario:** the shard's response IDs are `encode(render(prefix + answer))[len(prefix):]`. That is not
  necessarily what Hy4 generated: (a) BPE re-encoding of generated text can merge differently from the sampled token
  sequence; (b) the server's reasoning parser may strip or move whitespace between the trace, `</think:opensource>` and
  the answer (the Hy4 template re-inserts tags with no whitespace, `chat_template.jinja:287`), so the rebuilt span
  contains joins the teacher never produced. CE then trains on off-teacher token sequences, and the "T=1 matches
  teacher" KL baseline is measured on slightly out-of-distribution text. The prefix side is fine (encoded alone, the
  same way the server encodes it; preflight checks parity).
- **Fix:** request token IDs from Radiance if it can return them (or logprobs with token IDs) and store them; otherwise
  add a check on the sample: re-render each collected row, compare `len(response_ids)` with the server's
  `completion_tokens` (already saved) and report the mismatch rate; drop rows whose counts differ by more than 1-2.

### M5. Data ↔ trainer interface gaps (shards are read the same way, but not checked)
`trainer/src/loop_trainer/cli.py:15-44, 89` at `0d07627`; `trainer/src/loop_trainer/objective.py:95`.

- **What matches (verified):** the trainer slices `ids[:length]`, uses `loss_mask[:, 1:]` against logits for
  `ids[:, :-1]`, and accepts exactly the two mask shapes the data writes (all zero, or zeros then ones from
  `prompt_len` to `length`). `teacher_span == [prompt_len, length]` is checked. Pads are sliced away.
- **Gaps:** (a) `--data` takes one JSONL file; the pipeline writes `train-00000.jsonl, ...` plus `manifest.json`, so the
  user concatenates by hand and the manifest's `tokenizer` fingerprint, `pad_id`, `sequence_length` and `teacher` are
  never checked against the model being trained. A Moonlight shard given to a Qwen run fails only if an ID ≥ Qwen's
  vocab happens to occur; a Qwen shard given to a Hy4 run would pass the vocab check and train on garbage.
  (b) KL is averaged over all positions including the system/user prompt (`kl_sum / targets.numel()`);
  `teacher_span` is not used, so retention-only chat rows and prompt tokens dominate the KL term.
  (c) `stop_ids` must be set per model (Hy4 terminator is 120025, Moonlight 163586, Qwen 151645); nothing ties it to
  the shard's terminator.
- **Fix:** trainer accepts a shard directory, reads `manifest.json`, and refuses to start unless the manifest's
  tokenizer fingerprint matches the model's tokenizer files and `sequence_length ≤ seq_len`; write `stop_id` into the
  data manifest and check it against `loss.stop_ids`. Decide (PM) whether KL should be restricted to `teacher_span`
  or to the whole sequence, and document it in the contract.

### M6. Decontamination misses short prompts
`data/pool.py:107-112, 236, 250`.

- **Failure scenario:** `grams()` yields nothing for texts under 13 words, so both a short training prompt and a short
  eval prompt are protected only by exact normalised-text equality. QASC questions are typically 8-12 words
  (e.g. "What do plants need to grow?"), as are many ARC/OpenBookQA/MMLU stems and short GSM-style problems; a
  near-duplicate with one changed word, different punctuation-free phrasing, or the eval's answer options appended
  passes. The science bucket is the largest after math in the pilot (5,000 prompts).
- **Fix:** for prompts under 13 words, fall back to a smaller n (e.g. 8-gram, or whole-text normalised match after
  removing stop words) against eval items of the same type; or compare against the eval *question stem* field rather
  than the formatted prompt. Log how many training prompts had no 13-grams.

## Low

### L1. Non-`URLError` transport exceptions escape without saving in-flight work
`data/collect.py:63, 221`. `http.client.IncompleteRead`/`HTTPException` (body cut off mid-read) is neither `URLError`
nor `OSError`, so it is not retried, escapes `collect_pending` past the `except (RuntimeError, ValueError)` drain
(in-flight results are discarded) and past `main()` (traceback instead of `data: ...`). A truncated body that parses as
bad JSON raises `JSONDecodeError` (a `ValueError`) and is not retried either. **Fix:** catch `http.client.HTTPException`
and `json.JSONDecodeError` as retryable transport errors inside `complete()`.

### L2. 120 s timeout on a non-streaming request can cascade under queueing
`data/__main__.py:53`. The socket timeout covers the whole wait for the first byte, i.e. queueing plus the full
generation. If Radiance runs fewer concurrent slots than `--clients 16`, queued requests wait for others' full 1,800-token
generations, time out, and are re-sent while the server still computes the abandoned ones, adding load. **Fix:** set
`--clients` ≤ server slots, and timeout ≥ `max_tokens / min_per_stream_rate × 2` (≈ 300-600 s); use backoff with jitter.

### L3. Quotas are applied before decontamination, so buckets under-fill silently
`data/pool.py:238` picks the first `quota` IDs, then `:250` (13-gram block) and `:263-274` (cross-split block) drop
some of them without back-filling. **Fix:** select in hash order until the quota of *emitted* rows is met, or report
"requested vs emitted" per bucket in the manifest.

### L4. Sandbox blocks threads, so a common competitive-Python idiom is a false reject
`data/verify.py:22` (`RLIMIT_NPROC 0`). Verified: `threading.Thread(...).start()` → `RuntimeError: can't start new
thread`. Many Codeforces-style Python solutions run `main` in a thread with a raised stack size for deep recursion.
False rejects only (safe), but it lowers the already small code yield (≈1,848 eligible). **Fix:** allow a small NPROC
(e.g. 8; the process is still in its own PID namespace, `--die-with-parent`, CPU-limited), or note it in the prompt
suffix ("do not use threads").

### L5. Sandbox root is a writable tmpfs; CPU limit is not tied to `--test-timeout`
`data/verify.py:93-98`. Verified a write to `/x` succeeds (bwrap's in-memory root). `--fsize` caps each file at 256 KB
but not the number of files, so a hostile program can fill RAM-backed tmpfs at disk speed for up to 2 s (≈1-2 GB
transiently). `--cpu=2` is fixed while `--test-timeout` is configurable. **Fix:** `--remount-ro /` after the binds (or
`--tmpfs /tmp --size`), and derive `--cpu` from the timeout. Isolation otherwise verified: no network (connect
fails), no `/home`, no `/proc`, `fork` blocked, environment cleared, expected outputs never mounted.

### L6. Code checks accept weak test sets
`data/pool.py:128` accepts problems with a single test case. APPS rows often carry only the statement's samples, so a
solution that special-cases the sample input passes. **Fix:** require ≥ 3 cases (or ≥ 2 distinct inputs), or flag
`n_cases` in the row and down-weight.

### L7. Math normalisation: two lenient equivalences, and LaTeX delimiters cause false rejects
`data/verify.py:56-57, 37`. Verified true: `"Final answer: 0.5"` vs reference `"50%"` (a decimal accepted where the
problem asks for a percent) and `"$5"` vs `"5"` (intended). `\( … \)`, `\[ … \]` and `x = 5` are not stripped, so
those are rejected; only the last line is read. False accepts are rare; this is mostly yield. **Fix:** accept the
percent equivalence only when the candidate also ends in `%`; strip `\(`/`\)`/`\[`/`\]` and a leading
`<var> =`; also accept a final `\boxed{}` anywhere in the last paragraph.

### L8. Think-mode rows with an empty trace are accepted
`data/verify.py:150-151` rejects a trace in no-think mode but not a missing trace in think mode. Rows where Hy4 skipped
reasoning under `reasoning_effort: high` are then trained as "thinking" examples. **Fix:** count them separately
(`think_without_trace`) and decide (PM) whether to keep them.

## Info

- **I1. Licences.** OpenMathInstruct-2 (CC BY 4.0): problems and labels were generated with Llama-3.1-405B; the
  Llama 3.1 licence's naming/attribution clause for models trained with its outputs applies if the adapter is ever
  distributed. UltraChat 200k (MIT): opening turns were generated with OpenAI models; OpenAI's terms on using outputs to
  build competing models are a consideration for release, not for private learning. TACO (Apache-2.0) and APPS (MIT)
  contain problem statements scraped from Codeforces, AtCoder, LeetCode and others whose own terms apply. QASC (CC BY
  4.0) is clean. Attribution fields are carried per row and in the pool manifest (good). The Tencent Hy License clause
  on using Hy4 outputs to train was "not re-read" per `inputs/data.md`; it must be read before any release. All fine
  for private, non-distributed learning use.
- **I2. Eval overlap to check.** TACO's train split merges APPS and other sources; check whether it includes APPS
  *test* problems if APPS-test or a derivative is an eval. OpenMathInstruct-2 is augmented from GSM8K/MATH *train* and
  was decontaminated upstream against their test sets; still pass GSM8K-test and MATH-500 prompts as `--exclude`.
  The same problem can appear in both TACO and APPS with small wording changes (dedup is exact-text only).
- **I3. Environment.** The worktree venv is Python 3.13 while the brief says 3.14, and the sandbox runs submissions
  under the system `/usr/bin/python3` (3.14.4), with a different stdlib than the collector. Harmless; record it.
- **I4. Moonlight specials** cover 258 IDs past the BPE ranks (163,584 + 258 = 163,842 > vocab 163,840); this copies
  upstream `tokenization_moonshot.py` exactly, and the two extra IDs never occur.

## Verified correct (no finding)

- **Shard layout:** prompt prefix and response encoded separately (prefix matches what the server tokenises; tested
  against Hy4/Qwen/Moonlight real tokenizers); `full.startswith(prefix)` guards template drift; response must end with
  the single-token turn terminator (Qwen `<|im_end|>` 151645, Moonlight `<|im_end|>` 163586, Hy4
  `<｜hy_end:opensource｜>` 120025), which is inside the loss span; trailing template newline stripped; overlength
  documents dropped whole (no truncation, no packing); `length`, `prompt_len`, `teacher_span` and `loss_mask`
  consistent; retention chat gets an all-zero mask; control tokens in prompt/answer/trace rejected.
- **Hy4 template:** think mode prefix ends with `<think:opensource>`, no-think with `<think:opensource></think:opensource>`;
  the final assistant's `reasoning_content` is rendered because it follows the last user turn; no stripping in the
  template; `reasoning_effort` is passed both to the server (`chat_template_kwargs`) and to local rendering.
- **Resume/dedupe:** SQLite primary key on prompt ID, single-writer `flock`, config fingerprint (pool hash, model,
  endpoint, tokenizer hashes, limits) refuses mismatched resumes, duplicate pool IDs rejected, output rewritten
  atomically in ID order, dry-run isolated by fingerprint and a loopback stub; in-flight successes are saved before
  aborting. No credentials are written; redirects and proxies are disabled for the API key.
- **Shard writer:** one split per shard, temp directory renamed into place, refuses an existing output directory.
