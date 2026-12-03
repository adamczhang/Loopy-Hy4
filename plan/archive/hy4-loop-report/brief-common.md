# Common brief: Hy4-flash loop adapter, "what it would take" (plan `hy4-loop-report`)

Read this first; your own brief adds only the task.

## The project

A "loop" re-runs a middle block of a model's layers T times per token; a small trained adapter (frozen base, entry
gate, mixers, rank-16 LoRAs, alesha-pro's recipe for Qwen3.8-Flash-Next) teaches the model to use the extra passes.
The owner (Adam) wants a loop adapter for **Hy4-flash** (Tencent), served by Radiance from the IQR-V4 u3 container
`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad`. No trained Hy4 loop adapter
exists anywhere.

**Owner's decisions (2026-12-02):**
- Goal: **learn the training stack.** Hy4 is the vehicle; a gain is the bonus.
- Route: **learn small, then a Hy4 pilot.** Learn the trainer locally on a small model that fits our cards (free),
  then one short rented Hy4 training pilot to measure real speed and loss. Full Hy4 training only on later approval.
- Budget: **$100 total rental**, with as much as possible done by subscription: Claude agents do all desk work
  (research, trainer code, data prep, dry runs), and flat-fee GPU plans (Colab Pro/Pro+, Paperspace, Lightning,
  Kaggle and the like) are compared against hourly rental.
- Quality bar (for later phases): a clear paired gain (about +2 points or more on a held-out probe set, T=2 vs stock
  T=1, no BetterBench regression).
- Timeline: **the report today.** Later phases paced around GPU availability.
- Style: each phase ends with a short plain-language explainer; the owner approves rentals and phase changes.

## Inputs (read only the sections you need)

`/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/context/`:
- `FEASIBILITY.md` — the earlier study. Sections 0 (verdict), 2.5-2.6 (block choice, risks), 3b (training: what the
  Qwen and DeepSeek successes spent, memory fit, unverified H200 estimate 40-100 h / $200-600), 4 (paths G0/A/C/B,
  effort), 5 (not verified). Its estimates are **unverified**; your job includes checking them.
- `SPIKE.md`, `NOTES.md` — how a loop fits a Radiance architecture plugin; the loop math.
- `SURVEY.md` — public loop work and the owner's local models.

Key external sources: Hugging Face transformers PR 50903 (PyTorch Hy4 forward, not released); `tencent/Hy4-flash`
and `tencent/Hy4-flash-FP8` on Hugging Face; `jasontitus/loopedqwen-next` (MIT trainer: `scripts/train_fp8_sft.py`,
`train_fp8_rlvr.py`); `jasontitus/mlx-stq-trainer`; `alesha-pro/Strata` branch `feat/looped-qwen4exp`; keptn's plugin
at codeberg `keptn42/radiance-exl3-oot` (Apache-2.0). Local copy of keptn's project:
`/run/media/adam-zhang/LAB/Projects/radiance-exl3-oot` (read-only).

## Machine (RED-LINUX)

Ryzen 9 9950X3D (16 cores / 32 threads), 121 GiB RAM, 4x Radeon AI PRO R9700 (gfx1201, RDNA4, 32 GiB each, 128 GiB
total). ROCm 10.2 at `/opt/rocm/core-10.2`. Python 3.14 (`python3`), `uv` for venvs (venvs and caches go inside
your `out/` folder, never the home folder). Models live in `SERVE/models/hf/<owner>/<repo>/` (catalog
`/run/media/adam-zhang/SERVE/model_library.md`; read it, do not edit).

## Rules

- **Desk work only in this plan.** Reading, web research, writing, small scripts: free (`cpu` lane).
  **No builds, test suites, model loads, downloads over 1 GB, or anything on the GPUs** without the PM's go: the
  lanes are shared with another project that holds them now (lock
  `/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`). `pip download`
  or `pip index` of a wheel list is fine; installing PyTorch is not.
- **Never touch** `/run/media/adam-zhang/LAB/Projects/radiance-looped-qfn` or any running `bin/radiance` server.
- **No renting, sign-ups, accounts, purchases or contacting people.** Read public pricing pages only. No secrets.
- **Prices must be real and current:** cite the page URL and the date read (2026-12-02); say "not found" rather than
  guess. Mark every estimate as an estimate and show the arithmetic.
- **Git:** never commit, push, merge, rebase or tag.
- **Context:** keep outputs short; details go into files under your `out/<your-name>/`.
- Plan folder: `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-loop-report/`; write only to
  `out/<your-name>/` there.

## Report format (your final message, 10 lines at most)

```
STATUS: done | blocked | failed — one line
RESULT: up to 5 lines (numbers, verdict)
FILES: paths under out/<name>/ (details live there)
ASK: questions for the PM, or "none"
```

## Agent models (owner, 2026-12-02)

Research and reports: Claude Opus 5.5 or Fable. Coding work in later phases (trainer port, data prep, dry runs):
Codex `gpt-6.2-sol` at high effort, which uses the owner's OpenAI subscription credits.
