# Brief: m3-triton (Codex) — GPU decode and the engine-linked check (plan.md M3 steps 4-6)

> **Superseded in part (2026-12-03 afternoon):** the engine is now stock Radiance 2.4.1 + keptn r3.2 and all agents are Opus (see `brief-common.md` "Engine and state" and `plan.md`). Any fork path, `de153052` or Codex mention below is historical; the PM's resume message gives the current task.

Read `brief-common.md` in this folder first, then `out/m3-decoder/REPORT.md`, `DESIGN.md` and
`out/m3-decoder-review/REVIEW.md`. Outputs: `plan/hy4-m2-m3/out/m3-triton/`. Work in your own worktree of the
hy4-loop-adapter repo (base `main` `d000202`). **Desk only for now:** another agent holds the GPU lane and builds are
CPU-heavy, so no GPU runs and no engine builds; write the code and CPU-side tests, and leave exact commands for the GPU
and build steps, which the PM schedules. No commit.

1. **Triton decode kernels** for the routed experts (EXL3-V3 `mad`, all six (kind, rate) pairs in m350) into the
   per-layer BF16 scratch, plus any trunk format that is decoded on device. Must equal the CPU reference decoders
   **bitwise** (decode in f32, then the same BF16 rounding). Write a test that runs both and compares per tensor
   (skips cleanly without a GPU). ROCm/gfx1201 locally and MI300X (gfx942) in the cloud: keep it portable.
2. **`rad-decode-dump`**: a small out-of-tree tool that links the M1 engine build (`engine/.worktrees/c9e9`, its build
   dir; `librad_core.a`, `libquant.so`; no engine source edits) and dumps `enc_decode_rows` output for chosen tensors
   to files the trainer's tests can compare against. CMake under `trainer/tools/rad-decode-dump/`; the build command
   for the heavy lane in your report.
3. **Full-model parity harness** (script only): compares the trainer's m350 forward against Radiance m350 layer taps,
   per the review's list: rows ≤256 tokens; Radiance's router and indexer choices held fixed; layers 0, 1, 11, 21, 31,
   one sliding-window layer, one indexed layer, 41 and the head; an explicit check of the routed `down` orientation;
   tolerance from the engine's host-parity numbers. Find how Radiance exposes taps/dumps in the fork (read-only) and
   write the exact server config and commands.
4. **One-step GPU train check** script: student = teacher at T=1 (adapter at init), peak memory vs the ~128 GB budget,
   decode time per layer.

Report in the 10-line format, with which pieces need GPU or heavy-lane time and how long each should take.
