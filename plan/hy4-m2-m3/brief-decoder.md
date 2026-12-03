# Brief: m3-decoder (Codex) — the m350 base path for the trainer

> **Superseded in part (2026-12-03 afternoon):** the engine is now stock Radiance 2.4.1 + keptn r3.2 and all agents are Opus (see `brief-common.md` "Engine and state" and `plan.md`). Any fork path, `de153052` or Codex mention below is historical; the PM's resume message gives the current task.

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/m3-decoder/`. Work in your own worktree of
the hy4-loop-adapter repo (you were given one). **Desk and light CPU only:** a GPU job is running (m2-runner holds the
lane), so no builds of the engine, no GPU, no long CPU-heavy runs. Small unit tests and short numpy/torch-CPU checks
on slices of the .rad file are fine (check drive temps before reading more than a few GB). No commit; the PM reviews
and commits.

## Goal (plan.md M3 step 4)

Add an m350 base path to `trainer/src/loop_trainer/` so the trainer's frozen Hy4 base and its T=1 teacher come from
`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad` instead of Tencent's FP8
weights. Keep the FP8 path working (it is the fallback).

Read first: `plan/hy4-serve-g0/out/mseries-train/REPORT.md` and its `decode_probe_m350.py`, `exl3i_dump.c`,
`oracle-compare.log`; `plan/hy4-serve-g0/out/u3-native/REPORT.md` (trunk formats, `.rad` layout, fit); the trainer's
current Hy4 backend (`hy4.py`, `hy4_weights.py`, `hy4_layers.py`, `fp8.py`, `prelude.py`, `weights.py`).

## Deliverables

1. A `.rad` reader (header, tensor table, offsets, per-tensor format ids; memory-mapped, read-only).
2. Torch decoders, CPU reference versions first: trunk formats (u5 trellis, i8 per-128, Engram E4M3 rows, plus the
   FWHT and scales as the container defines) and EXL3-V3 `mad` routed experts. Each must match keptn's C reference
   (`exl3i_decode.c`, compiled locally as a small test helper; the u3-native report names the engine's
   `enc_decode_rows` as the trunk reference) **bitwise in f32** on chosen tensors of every format. Tests in `trainer/tests/`.
3. `load_hy4_rad()` and a base-weights provider the existing Hy4 layers use: per-layer just-in-time decode into a BF16
   scratch, frozen (no grads on base weights; activation grads must flow). Routed experts decoded per layer visit.
4. A GPU decode path is a later step (Triton, after the CPU reference is bit-exact); leave a clear seam for it and
   write down the design in `out/m3-decoder/DESIGN.md` (memory plan for the MI300X ~128 GB estimate, decode cost).
5. Config switch: `base: fp8 | rad` with the `.rad` path and an expected sha256/revision (`39c05295`).

Report: the 10-line format, with test counts, which formats are bit-exact, and what is left for the GPU step and for
the engine-linked `rad-decode-dump` check (plan.md M3 step 5), which the PM will schedule on the heavy lane later.
