# Common brief: Hy4-flash loop adapter (plan `hy4-m2-m3`: engine move, M2 re-check, M3, M4)

The critical path is `plan.md` at the repo root (rewritten 2026-12-03); read its "Next steps" first.

Read this first; your own brief adds only the task.

## The project

A "loop" re-runs a middle block of a model's layers T times per token; a small trained adapter (frozen base, entry
gate, mixers, rank-16 LoRAs — alesha-pro's recipe for Qwen3.8-Flash-Next, trainer `jasontitus/loopedqwen-next`, MIT)
teaches the model to use the extra passes. We are building one for **Hy4-flash**, served by Radiance from keptn's EXL3-V3
**m350** container `/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad` (owner
decision 2026-12-03; replaces u3). The adapter is trained **m350-native** (frozen base and teacher = this file).
The owner's goal is to **learn the training stack**; a quality gain is the bonus.

**The route (owner-approved, 2026-12-02; updated 2026-12-03):** learn the trainer on a small model locally
(Qwen2.5-0.5B smoke test; Moonlight skipped), check the m350 trainer base against the serving engine (layer-wise
parity), collect pilot data on the engine, then one rented Hy4 pilot on **one MI300X 192 GB** (ROCm), **150 steps,
$100 cap**, after the owner's OK.

**Fixed design choices (trainer and plugin must agree):**
- Hy4 loop core **layers 11-20** (0-based), coda LoRA on 21-28, `engram_rule: anchor` (the Engram at layer 11 sits at
  the core's entry and is added once). The untrained sweep may later change this; keep the core a config value.
- Adapter file format: the contract in `out/inputs/plugin.md` section (c) (Qwen port key scheme, F32, 3072x4 = 12,288
  wide stream). Any change to it goes through the PM.

## Inputs (archived build plan `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/archive/hy4-loop-build/out/inputs/`)

`REPORT.md` (sections 2-5: phases, data, compute), `trainer.md` (the loopedqwen-next trainer and the Hy4 port list),
`hy4-pytorch.md` (transformers PR 50903, FP8 loading, memory), `rocm-local.md` (PyTorch on ROCm for gfx1201; avoid
`expandable_segments`, pytorch #204212), `warmup.md` (warm-up models), `data.md` (training-data plan),
`plugin.md` and `risks.md` (serving plugin). Background: `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/context/`.

Local models (read-only; never modify): `/run/media/adam-zhang/SERVE/models/hf/Qwen/Qwen2.5-0.5B-Instruct`,
`/run/media/adam-zhang/SERVE/models/hf/moonshotai/Moonlight-16B-A3B-Instruct`, the m350 container above.
Read-only references: `/run/media/adam-zhang/LAB/Projects/radiance-looped-qfn` (the Qwen loop port: `loop_adapter`,
`loopk`, tests) and `/run/media/adam-zhang/LAB/Projects/Radiance` (stock Radiance 2.4.1 source, SDK, docs).

## Machine (RED-LINUX)

Ryzen 9 9950X3D (16 cores / 32 threads), 121 GiB RAM, 4x Radeon AI PRO R9700 (gfx1201, 32 GiB). The serving engine is stock Radiance v2.4.1 + keptn's plugin (see "Engine" below), ROCm as keptn's docs say for gfx1201. PyTorch uses its own ROCm 10.2 wheel. Python 3.14 (`python3`) and `uv`; put venvs and caches **inside your worktree** under `.venv/`
or `.cache/` (git-ignored), never the home folder. A CPU-only PyTorch wheel is fine for now; the ROCm wheel comes with
the GPU phases.

## Rules

- **Lanes:** GPU and heavy steps run only after the PM's "lane go" message, one at a time, each wrapped in
  the shared lock: `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock <cmd>`.
  Builds alone on the machine: `ninja -j32`. **Favor TP4 for development and tests** (HIP 0-3, buses 03 06 09 20;
  Adam 2026-12-03: real-world use is TP2 and TP4, so every correctness gate covers both). TP2 on HIP 0+2 (buses 03 and
  09, the x8 cards); TP1 on HIP 0 or 2; never HIP 4 (iGPU); check the device mapping before use.
- **Servers:** a server you start is stopped when its test ends (one SIGTERM, wait). Never stop a server you did not
  start; check `pgrep -fa bin/radiance` first. Never touch `radiance-looped-qfn`, `RadianceHy4Flash` or `Radiance` files.
- **Drive temperatures** before heavy disk work (loading the ~100 GB m350 file); pause new disk-heavy work at 81°C:
  `for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = nvme ] && printf '%s %s°C\n' "$(xargs < $h/device/model)" "$(awk '{printf "%.0f", $1/1000}' $h/temp1_input)"; done`
- **No overclock or power-cap changes.** No renting, sign-ups or secrets.
- **Git:** work in your worktree only; never commit, push, merge, rebase or tag.
- **Outputs:** logs and results in `out/<your-name>/` of this plan; keep reports short.

## Report format (your final message, 10 lines at most)

```
STATUS: done | blocked | failed — one line

## Engine and state (2026-12-03, afternoon)

- **Engine (owner decision):** unmodified **stock Radiance v2.4.1** (`/run/media/adam-zhang/LAB/Projects/Radiance`,
  read-only, binary `build/bin/radiance`) + **keptn's plugin repo** `codeberg.org/keptn42/radiance-exl3-oot` at tag
  `exl3-2.4.1-r3.2` (`6e3f284`), cloned at `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn`; our loop lives
  on its local branch `hy4-loop/port-r3.2` (never pushed). Plugin home `keptn/.home`. Until the keptn-porter's
  `out/keptn-port/gpu-check.md` lands and Gate 1 passes there, nothing else runs on GPU.
- Serve m350 with `exl3i` in the kernels line and `RADIANCE_HY4_ENGRAM_EPS=f32`. Loop env (same names as before):
  `RADIANCE_LOOP_PASSES`, `_DAMP`, `_CORE`, `_MODE`, `_ROUTE`, `_ENGRAM`, `_GRAPH`; the loop note shows in `/graph`.
- **Retired:** Code000's fork (`engine/`, `engine/.worktrees/c9e9`, commit `de153052`) is a read-only reference only.
  Configs and scripts that point at it (`plan/hy4-serve-g0/out/mseries-serve/scripts/`, `.../m1-runner/gate1/scripts/`)
  are templates: copy and re-point to stock Radiance + the keptn plugin home; never run the fork.
- Research: `plan/hy4-serve-g0/out/mseries-train/REPORT.md` (m350 decoder), `out/u3-native/REPORT.md` (trunk formats),
  `out/inkling/REPORT.md` (evaluate on reasoning, math, code; knowledge doesn't move with passes).
- **Agents:** Claude Opus for all work (owner, 2026-12-03); no Codex.
- Lanes: GPU and CPU-heavy work never overlap; one at a time under the heavy lock. Desk agents run only light CPU work
  unless the PM hands them the heavy slot.
