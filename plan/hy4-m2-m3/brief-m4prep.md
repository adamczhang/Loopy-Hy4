# Brief: m4-prep (Codex) — pilot data pipeline on m350 (plan.md M4, desk part)

> **Superseded in part (2026-12-03 afternoon):** the engine is now stock Radiance 2.4.1 + keptn r3.2 and all agents are Opus (see `brief-common.md` "Engine and state" and `plan.md`). Any fork path, `de153052` or Codex mention below is historical; the PM's resume message gives the current task.

Read `brief-common.md` in this folder first, then `plan.md` M4, `plan/archive/hy4-loop-build/out/inputs/data.md`, the
`loop_data/` package and its tests, and `out/m2-runner/README.md` (the M2 probe set and its ids). Outputs:
`plan/hy4-m2-m3/out/m4-prep/`. Work in your own worktree of the hy4-loop-adapter repo (base `main` `d000202`).
**Desk and light CPU only** (another agent holds the GPU lane): no servers, no GPU. Small public dataset downloads go
under the worktree's `.cache/` (git-ignored). No commit.

1. **Point collection at Radiance m350** on our build (`brief-common.md` engine section; serve with
   `RADIANCE_HY4_ENGRAM_EPS=f32`, `exl3i` in the kernels line). Tencent's recommended sampling, 50% direct / 50%
   thinking, 2,048-token rows; tokenizer pinned as in `trainer/configs/hy4-flash-m350-mi300x.json`.
2. **Held-out test set and probe set with headroom.** M2 showed the base scores 73/80 (91%) on easy items, which
   cannot show a +2-point gain. Build the M8/M10 held-out set so the m350 baseline lands around **50-70%**: harder
   math (e.g. competition-level with numeric answers), harder code (unit-tested, sandboxed, no network), and multi-step
   reasoning; weighted to reasoning/math/code (knowledge doesn't move with passes). Size it for a paired test that can
   detect +2 points (state the power calculation). Exclude the M2 probe ids and decontaminate against the training
   prompt pool (n-gram overlap). Freeze it with a manifest and hashes.
3. **Prompt pool** for ~5M pilot tokens (OpenMathInstruct-2, TACO/APPS, QASC, UltraChat per data.md), deduplicated and
   decontaminated against the held-out set; the stop rule on drop-rate skew by source and difficulty.
4. **A runbook** for the GPU collection: exact server YAML, client command, expected throughput (8-client aggregate on
   m350 is unmeasured; estimate from u3's ~345-480 tok/s minus ~20%), time for 5M tokens, resume-on-interrupt, and the
   checks the PM shows the owner at Gate 2 (counts, drop rates, samples).

Tests for anything new in `loop_data/`. Report in the 10-line format.
