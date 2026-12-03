# Brief: parity-iso (Opus) — S1 fix + isolated-MLP parity check for layers 0-1

Read `brief-common.md` in this folder first, then `out/parity-review/REVIEW.md` and `DIAG.md` (the diagnosis this
builds on). Work in the Triton worktree `/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e`
(branch `t3/m3-triton-implementation`, at `f6ee293`, the reviewed parity fix). Outputs: `out/parity-iso/REPORT.md`
plus logs. **No commits, no GPU** (the PM runs the GPU step from your command); CPU tests under the heavy lock.

## Tasks

1. **S1 (REVIEW.md):** with no `rad_expert_stage_gb` budget, lease the banks right after register so MI300X
   allocation order matches `3cf3d79`. Add a test that pins this.
2. **Isolation check for (d) short, per DIAG.md "Fix":** feed the engine's own `ffn_in` tap into the trainer's MLP for
   layers 0 and 1 (and 2-3 detail layers as controls) and compare `mlp_out` at 2^-7; run layer 0 in f32 too; and a
   chained run. Also compute each layer's trainer BF16-vs-f32 floor. Output a table per layer: isolated error,
   f32 error, engine floor, trainer floor, current limit, proposed `limit_i = max(2^-7, 2×engine floor, 2×trainer floor)`.
   **Do not change the gate itself**; write the proposed limits into the report and make the harness able to apply
   them behind an explicit flag (default off).
3. CPU tests: the existing suite plus new tests pass; say how many.
4. Give the PM the exact GPU command (HIP 0 only, under the heavy lock, ~10 min) and what pass/fail looks like:
   precision (isolated errors within the floors) vs a real mismatch (isolated error far above both floors).

Report in the 10-line format.
