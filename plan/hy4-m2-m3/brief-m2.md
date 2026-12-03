# Brief: m2-runner (Opus) — close M1 on m350, then M2 short untrained loop test

> **Superseded in part (2026-12-03 afternoon):** the engine is now stock Radiance 2.4.1 + keptn r3.2 and all agents are Opus (see `brief-common.md` "Engine and state" and `plan.md`). Any fork path, `de153052` or Codex mention below is historical; the PM's resume message gives the current task.

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/m2-runner/`. You hold the GPU lane
(standing owner go; lane rules apply: heavy lock for the whole GPU session, check the cards are idle, never HIP 4, drive
temps, pause at 81°C, retry once on startup SIGSEGV #359, stop every server you start). No source edits, no commits.

## Step 0 — close M1 on m350 (~15 min)

Gate 1 (a) on m350: plain T=1 on our build `de153052` must equal stock, bit for bit, on the 4 greedy prompts and the 5
G0 traces. "Stock" = the c9e93c74 base build (`hy4-loop/base-c9e93c74`; if its build no longer exists, record the loop
build with no loop variables set vs `RADIANCE_LOOP_PASSES=1` explicitly, and say which you did). Same YAML, add
`RADIANCE_HY4_ENGRAM_EPS=f32` to both. Also record the m350 greedy hashes as the new reference set.

## Step 1 — probe set (desk, before the GPU session)

Build a small paired probe set, weighted to reasoning, math and code (knowledge questions don't move with passes):
about 60-80 items with automatic answer checks (e.g. GSM8K-style math with a numeric answer, short code tasks with
unit tests run locally in a sandboxed subprocess, multiple-choice reasoning). Use public datasets; small downloads go
under `.cache/` in this plan's out folder (not the home folder). Keep it **separate from the M4 held-out set** (M4 will
build its own; record your item ids and sources so M4 can exclude them). Greedy decoding, direct answers (no
thinking) and a token cap so each config runs in ~10 min.

## Step 2 — the short untrained sweep (~2 h GPU)

On m350, TP2, our build, one server start per config:
- baseline: stock T=1 (loop variables unset);
- cores **11-20** and **21-30**, `MODE=block`, `ROUTE=fresh`, `ENGRAM=anchor`, T=2, damping **λ = 1.0 and 0.5**.

That is 1 + 4 = 5 configs. If time allows (stay under ~2.5 h total GPU), add T=3 at the better core's best λ.

Per config record: accuracy on the probe set (paired, per item), number of items flipped right→wrong and
wrong→right vs baseline, mean output length, any degenerate output (repetition, empty, broken format), 1-client
tok/s, and the `/graph` loop note.

## Verdict to report

Untrained, a second pass is expected to *hurt* (the adapter learns to make it useful). The question is how much and
where: does 11-20 hold up at least as well as 21-30? Does damping 0.5 keep it near baseline? Any sign the m350 core
(layers 11-15 at 2.5 bits) is fragile? Recommend: keep 11-20, or switch to 21-30 (plan rule: only on a clear margin).

`out/m2-runner/README.md` (verdict first, table per config, paired stats), raw files, scripts. 10-line report.
