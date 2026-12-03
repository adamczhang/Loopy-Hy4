# Common brief: Looped Qwen3.8-Flash-Next on Radiance (plan `looped-qfn`)

Read this first; your own brief adds only the task.

## The project

Run alesha-pro's **Looped-Qwen3.8-Flash-Next** adapter (268 MB FP32 overlay, re-runs layers 16-31 T times) on
**StillDeadcode's IQR-V4 container** with Radiance 2.4.1, by forking the stock `qwen4exp` architecture plugin out of
tree (new project `LAB/Projects/radiance-looped-qfn`, its own Radiance home where the looped `qwen4exp_fp8.so` replaces
the stock one). The container is never modified; the adapter stays a separate file read by the plugin.
Full plan: `plan/looped-qfn/PLAN.md` (in this worktree). Read sections 2-5.

**Scope (owner):** TP2 only (buses 03 + 09) in this iteration. Design for TP2; TP4 only has to load and answer one
prompt later, so do not spend effort on TP4 paths beyond not breaking them.

## Paths

- Plan folder: `/run/media/adam-zhang/LAB/Projects/Radiance/.worktrees/looped-qfn-plan/plan/looped-qfn/`
  (`out/<your-name>/` is where you write; `out/inputs/` has the adapter's tensor list `adapter-tensors.txt`,
  `looped-ckpt_final.json` (loop config), `LOOPED_ADAPTER.md` (Strata's design doc) and the model card).
- Radiance upstream v2.4.1 source + build: `/run/media/adam-zhang/LAB/Projects/Radiance` (main checkout, commit
  `fe12b49a`; binary `build/bin/radiance`, stock home `build/radiance_home`). **Read-only** for you.
  Stock plugin: `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` (2,092 lines); blocks in `arch/common/` (`rad_block_gdn_q.h`,
  `rad_qsa.h`, ...); ABI in `abi/` (`rad_builder.h`, `rad_abi.h`); docs `docs/PLUGIN.md`, `docs/QSA.md`,
  `docs/LORA-ROTATED.md`, `spec.md`.
- Example of an out-of-tree plugin + own home: `/run/media/adam-zhang/LAB/Projects/radiance-exl3-oot` (keptn's
  EXL3 plugins; `home/` is a stock home plus extra `.so` files).
- Reference loop code (read on GitHub, branch `feat/looped-qwen4exp` of `alesha-pro/Strata`):
  `vllm_looped_qwen38/vllm_looped_qwen38/{modeling_looped_qwen4_exp.py,layers.py,loop_guards.py}` (the clearest
  math), `engine/src/inkling2/inkling2_loop.cpp`, `engine/src/kernels/cuda/loop_adapter.cu`,
  `engine/include/strata/kernels/loop_adapter.hpp`. Raw files:
  `https://raw.githubusercontent.com/alesha-pro/Strata/feat/looped-qwen4exp/<path>`.
- Target container: `/run/media/adam-zhang/SERVE/models/hf/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad`
  (113 GiB, arch `qwen4exp`, recipe `qwen4exp-iqr-v4.recipe` beside it). `build/bin/rad-info <file>` prints its entries.
- Models: normal models in `SERVE/models/hf/<owner>/<repo>/` with the upstream `README.md` beside them, cataloged in
  `/run/media/adam-zhang/SERVE/model_library.md` (update row, count, total, date line with any download).

## Machine (RED-LINUX)

Ryzen 9 9950X3D (16 cores / 32 threads), 121 GiB RAM, 4x Radeon AI PRO R9700 (gfx1201, 32 GiB). TP2 uses buses 03
and 09 (`HIP_VISIBLE_DEVICES=0,2`). ROCm 10.2 at `/opt/rocm/core-10.2` (`PATH=/opt/rocm/core-10.2/bin:$PATH
ROCM_PATH=/opt/rocm/core-10.2`). gcc-14. Python 3.14 (`python3`), `uv` available for venvs (put venvs and caches
inside your output or project folder).

## Rules

- **Lanes.** Reading, writing, design, small scripts: free (`cpu`). Builds, test suites, big data processing
  (`heavy`) and anything on the GPUs (`gpu`) run **only when the PM gives you the lane in your brief**, one at a
  time on the machine, under the shared lock: `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock <cmd>`.
  Alone: `ninja -j32`, `ctest -j16`.
- **Drive temperatures** before heavy disk work and if a job runs long; pause new disk-heavy work at 81°C:
  `for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = nvme ] && printf '%s %s°C\n' "$(xargs < $h/device/model)" "$(awk '{printf "%.0f", $1/1000}' $h/temp1_input)"; done`
- **Servers:** a server you start for a test is stopped when the test ends (one SIGTERM, wait). Never stop a server
  you did not start; check `pgrep -fa bin/radiance` first.
- **No overclock or power-cap changes**, ever (the cards run 240 W / -50 mV by the owner's choice).
- **Git:** work only in the worktree or project the PM names; never commit, push, merge, rebase or tag; leave the
  diff for the PM.
- **Context:** keep outputs short; details go into files under `out/<your-name>/`.

## Report format (your final message, 10 lines at most)

```
STATUS: done | blocked | failed — one line
RESULT: up to 5 lines (numbers, verdict)
FILES: paths under out/<name>/ (details live there)
DIFF: worktree path, branch, `git diff --stat` line, proposed commit message (code tasks only)
ASK: questions for the PM, or "none"
```
