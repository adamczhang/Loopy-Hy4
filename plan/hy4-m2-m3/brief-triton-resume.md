# Brief: m3-triton resume (Opus) — re-point the Triton/parity work to stock Radiance + keptn r3.2

Read `brief-common.md`, `brief-resume-common.md`, then your original `brief-triton.md`, the review
`out/m3-triton-review/REVIEW.md`, and your round-2 outputs `out/m3-triton/` (REPORT.md, RUNBOOK.md, capture-tp2.sh).
Worktree: `/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e` (branch
`t3/m3-triton-implementation`, uncommitted round-2 work — keep it). Outputs: `out/m3-triton/` (update in place).

## Task (desk only)
1. **Decode-dump tool:** it linked the fork's M1 build. Rebuild it against keptn's code at `8452620` (EXL3-V3 decode =
   `keptn/common/exl3import/.../exl3i_decode.c`; trunk formats from stock Radiance's SDK / keptn's build), built in
   your worktree or `keptn/build-dump/`, never in the fork. Its output must still equal the trainer's CPU decoders on
   the 46 real-tensor cases (CPU check; heavy lock for the build).
2. **Tap capture:** the fork had a tap/dump mechanism. Find out exactly how stock 2.4.1 + keptn r3.2 can dump the
   per-layer activations the layer-wise parity needs (stock Radiance features, keptn's plugin, env vars, `/graph`,
   debug builds). If there is no clean way without modifying stock Radiance, design the smallest option (e.g. a
   `// hy4-loop`-marked dump hook in our keptn branch, off by default and zero-cost when off) and **stop and report
   it** before writing it — the PM decides.
3. Re-point `capture-tp2.sh`, RUNBOOK.md and any config to the new engine (binary, `keptn/.home`, core-10.2 env,
   bf16 KV, card check 03/09). Re-derive the parity tolerance from the new engine's own numbers or docs (the 0.041
   rel-L2 figure came from the fork's docs; check whether stock/keptn publish one).
4. Fix any review leftovers still open in REVIEW.md. Run the CPU tests.

Deliver: the updated worktree (uncommitted), RUNBOOK.md with exact GPU steps for the PM (Triton bit-exact on HIP 0 →
TP2 tap capture → layer-wise parity on one card with negative controls → T=3 train check), and the 10-line report.
