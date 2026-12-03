# Common brief: Hy4-flash loop adapter, desk coding (plan `hy4-loop-build`)

Read this first; your own brief adds only the task.

## The project

A "loop" re-runs a middle block of a model's layers T times per token; a small trained adapter (frozen base, entry
gate, mixers, rank-16 LoRAs — alesha-pro's recipe for Qwen3.8-Flash-Next, trainer `jasontitus/loopedqwen-next`, MIT)
teaches the model to use the extra passes. We are building one for **Hy4-flash**, served by Radiance from the IQR-V4
u3 container `/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad`.
The owner's goal is to **learn the training stack**; a quality gain is the bonus.

**The route (owner-approved, 2026-12-02):** learn the trainer on small models locally (Qwen2.5-0.5B smoke test, then
Moonlight-16B-A3B warm-up), then one rented Hy4 pilot on **one MI300X 192 GB** (ROCm), **150 steps, $100 cap**.
An untrained loop is tested in our Radiance server before the pilot (path A).

**Fixed design choices (trainer and plugin must agree):**
- Hy4 loop core **layers 11-20** (0-based), coda LoRA on 21-28, `engram_rule: anchor` (the Engram at layer 11 sits at
  the core's entry and is added once). The untrained sweep may later change this; keep the core a config value.
- Adapter file format: the contract in `out/inputs/plugin.md` section (c) (Qwen port key scheme, F32, 3072x4 = 12,288
  wide stream). Any change to it goes through the PM.

## Inputs (plan folder `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-loop-build/out/inputs/`)

`REPORT.md` (sections 2-5: phases, data, compute), `trainer.md` (the loopedqwen-next trainer and the Hy4 port list),
`hy4-pytorch.md` (transformers PR 50903, FP8 loading, memory), `rocm-local.md` (PyTorch on ROCm for gfx1201; avoid
`expandable_segments`, pytorch #204212), `warmup.md` (warm-up models), `data.md` (training-data plan),
`plugin.md` and `risks.md` (serving plugin). Background: `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/context/`.

Local models (read-only; never modify): `/run/media/adam-zhang/SERVE/models/hf/Qwen/Qwen2.5-0.5B-Instruct`,
`/run/media/adam-zhang/SERVE/models/hf/moonshotai/Moonlight-16B-A3B-Instruct`, the u3 container above.
Read-only references: `/run/media/adam-zhang/LAB/Projects/radiance-looped-qfn` (the Qwen loop port: `loop_adapter`,
`loopk`, tests) and `/run/media/adam-zhang/LAB/Projects/Radiance` (stock Radiance 2.4.1 source, SDK, docs).

## Machine (RED-LINUX)

Ryzen 9 9950X3D (16 cores / 32 threads), 121 GiB RAM, 4x Radeon AI PRO R9700 (gfx1201, 32 GiB). ROCm 10.2 at
`/opt/rocm/core-10.2`. Python 3.14 (`python3`) and `uv`; put venvs and caches **inside your worktree** under `.venv/`
or `.cache/` (git-ignored), never the home folder. A CPU-only PyTorch wheel is fine for now; the ROCm wheel comes with
the GPU phases.

## Rules

- **No GPU use at all** (owner, 2026-12-02): no ROCm device, no `HIP_VISIBLE_DEVICES`, no Radiance server, no model
  loads onto a GPU. Use CPU and tiny random-weight configs for tests.
- **No heavy jobs.** The build/test lane is held by another project. Allowed: editing, reading, small scripts, unit
  tests that finish in under 2 minutes with at most 8 threads (`OMP_NUM_THREADS=8`, `pytest -n` at most 4), single-file
  syntax checks (`g++ -fsyntax-only`). Not allowed: full CMake/ninja builds, test suites over 2 minutes, loading a real
  model's full weights (reading a config, tokenizer or one tensor's header is fine). Need more? Stop and ask the PM.
- **Downloads:** pip/uv packages into your venv are fine. No model weights.
- **Never touch** the other project's folders (`radiance-looped-qfn`, `RadianceHy4Flash`, `Radiance` are read-only),
  any running `bin/radiance` server, or overclock/power settings.
- **No renting, sign-ups, accounts or contacting people. No secrets** in code, logs or files.
- **Git:** work only in your worktree on its branch. Never commit, push, merge, rebase or tag; leave the diff for the PM.
  Keep the upstream licence and notices for any code you vendor (MIT, Apache-2.0).
- **Outputs:** code in your worktree; notes, test logs and your design doc in the plan's `out/<your-name>/`.
- **Context:** keep outputs short; details go into files.

## Report format (your final message, 10 lines at most)

```
STATUS: done | blocked | failed — one line
RESULT: up to 5 lines (numbers, verdict)
FILES: paths under out/<name>/ (details live there)
DIFF: worktree path, branch, `git diff --stat` summary line, proposed commit message (code tasks only)
ASK: questions for the PM, or "none"
```
