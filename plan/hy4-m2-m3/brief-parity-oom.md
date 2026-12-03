# Brief: parity-fix (Opus) — layer-wise parity runs out of GPU memory

Read `brief-common.md` and `brief-resume-common.md` (ignore its "PM is running M2" line), then
`out/m3-triton/RUNBOOK.md` (sections (d) and (e)) and `out/m3-triton/REPORT.md`. Worktree:
`/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e` (branch `t3/m3-triton-implementation`,
committed `3cf3d79`). Edit there; no commits (the PM commits).

## What happened (PM run, 10:08 AM CT, `out/m3-triton/gpu-run.log`, `run-gpu.sh`)
RUNBOOK (b) Triton bit parity passed (7 passed; 1 skipped: `HY4_RAD_DECODE_DUMP` not set) and (c) all four TP2
captures succeeded (`out/m3-triton/capture-*-20261203-100453`). (d) failed at once:
`m350_parity.py compare --config ... --out capture-short-... --floor capture-short-f16-... --layerwise` on HIP 0 →
`m350_parity.py:283 compare` → `_build_backend(provider, loop.core_start, "parity")` (`hy4_rad.py:222`) →
`_load_layer` → `RadExperts.__init__` (`rad_weights.py:257`) → `provider._device_experts.stage` (`rad_triton.py:185`)
→ `torch.OutOfMemoryError` (31.46 GiB allocated by PyTorch on a 31.86 GiB card). The RUNBOOK promises 16-20 GB for
the layer-wise mode (one layer staged at a time); `_build_backend` appears to stage every layer's expert banks up
front even with `--layerwise`. (e) the T=3 train check (layers 11-20) did not run; check it will fit too (RUNBOOK
says 26-30 GB reserved — on a 32 GB card that is too tight if staging is the same).

## Task
1. Find the real cause (check, don't assume the above). Fix it so `--layerwise` stages one layer's experts at a time
   and frees them before the next, within the RUNBOOK's budget; same for the long SWA run. Make (e) fit one 32 GB
   card with margin (lease/evict expert banks per layer visit, as the pilot design intends), or say what it needs.
2. Add a CPU-testable guard or test (e.g. staged-bytes accounting) so a regression shows without a GPU.
3. Also wire `HY4_RAD_DECODE_DUMP` into RUNBOOK (b) so the skipped test runs.
4. You may run short GPU checks yourself on **HIP 0 only** (bus 03; `cards 0 03` from the RUNBOOK), each wrapped in
   `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock` — the PM's
   M4 calibration holds the lock until ~10:45 AM CT, so you will wait; keep each GPU check under 10 min and release
   the lock between them. No servers. Report peak memory for (d) short, (d) long and (e).

Deliver the fix (uncommitted), an updated RUNBOOK (d)/(e), and the 10-line report.
