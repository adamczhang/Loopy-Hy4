# Brief: parity-review (Opus) — review the parity OOM fix, then diagnose the layer 0-1 `mlp_out` gate failure

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/parity-review/REVIEW.md` and `DIAG.md`.
**Desk only: no GPU, no servers, no edits to the worktree, no commits.** The GPUs are running Gate S. CPU tests are
fine if they finish in a few minutes and run under the heavy lock (`flock -x .../heavy.lock`); check drive temps first.

## Part 1 — review (the PM commits only after this)

Uncommitted diff in `/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e` (`git diff` +
untracked `trainer/tests/test_expert_staging.py`; base commit `3cf3d79`). The fixer's report and logs:
`plan/hy4-m2-m3/out/parity-fix/`. Check, with file:line evidence:
1. Phase "parity" loads no layers up front; per-layer staging and freeing is correct; LRU eviction with
   `rad_expert_stage_gb` cannot evict a bank in use mid-layer or leak; pinned host copies don't double host RAM.
2. Other phases (training, the MI300X default, `--stage-gb` unset) behave exactly as at `3cf3d79`.
3. The new guards and tests actually fail without the fix (the fixer says so; verify by reading, or run them).
4. `m350_train_check.py` and `cli.py` changes: nothing silently changes what the T=3 train check measures.
Rank findings blocker / should-fix / nit, then "commit" or "fix first".

## Part 2 — diagnose (d) short: layers 0-1 above the limit

After the fix, layer-wise parity (d) short failed: layer 0 residual 0.014 and `mlp_out` at layers 0 and 1 (0.030,
0.018) against the 0.0078 limit. `mlp_out` reads 0.013-0.030 on every layer checked; only 0-1 fail because the
engine's own noise floor there is near zero. Head passed (KL 1.3e-4, top-1 100%); (d) long and (e) passed. Captures
and parity.json files are in `plan/hy4-m2-m3/out/m3-triton/capture-*` and `out/parity-fix/`.

Answer: is this a real mismatch between the trainer's m350 base and the engine (which would bias training), or a
gate whose limit is wrong for layers whose MLP is dense/different (Hy4's first layers may be dense MLP, not MoE —
check), or an fp precision difference (bf16 vs f32 accumulation, the Engram, the f32 `RADIANCE_HY4_ENGRAM_EPS`)? Use
the captures; do not run the engine. Propose the smallest fix or a justified per-layer limit, and what GPU check (if
any) would confirm it, with its time estimate. Don't relax the gate yourself.

Report in the 10-line format.
