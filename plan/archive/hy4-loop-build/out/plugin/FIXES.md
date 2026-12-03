# Path A review fixes · 2026-12-02

Based on the review of `b279a48` and `c138d40`. Changes are in the `plugin` worktree on branch `plugin`.

| Finding | Disposition |
|---|---|
| M1 | The preceding layer ends in a tail-0 junction at the core entry, even without an Engram. The entry attention declares its own input quantizer. The rotated-int8 fixture checks that the quantizer issues before the consumer and each entry KV write, including repeats. |
| M2 | Added graph cases for a non-Engram start, interior Engram under pass0, anchor refusal, both damping endpoints, a core ending at the last layer, and block route reuse. Tests check ordered KV stores, snapshot and lerp placement, Engram hash/gate counts, routing copy coverage, and the final head issue. |
| M3 | C++ compares its real `loop_schedule()` with the shared traversal fixture consumed by Python. The Python reference covers interior Engram rules and checks that repeated passes use the same layer's pass-zero IDs and weights for each token, while fresh routing recomputes them. |
| L1 | Removed the unused Path A entry snapshot and copy. Path B can declare its entry snapshot when it has a consumer. At 8,192 tokens the removal saves 192 MiB per rank. |
| L2 | Replay mask now mirrors the original rank-one mask. |
| L3 | Deferred histogram aggregation. The current heat-engine tally describes the last pass, and the stager gets the current pass's routing. Compare fresh versus reuse throughput at the A-gate before adding aggregation. |
| L4 | Declaration refuses a damped loop above 65,535 batched tokens, matching the kernel's row limit. |
| L5 | Kept whole-program liveness for buffers used by repeated operations. The A-gate now asks for T=1 and T=2 planner fit and arena deltas. Tightening lifetimes depends on those measurements and runtime validation. |

The [G0 runbook](G0-RUNBOOK.md#path-a-gpu-gate--zero-damping-parity-about-10-extra-min)
adds the roughly 10-minute TP2 check for core 11–20 at T=2, λ=0 with a T=1 serial-prefill baseline.
Both runs capture comparable greedy token logprobs. This is a Path A GPU gate after stock G0.

Six C++/HIP syntax invocations across five source files passed, as did the ten Python tests.
The graph and kernel tests were syntax-checked. Their execution, the GPU comparison and
arena measurements remain for the corresponding lanes. No build, model load, GPU use
or commit was performed. [Verification log](fix-checks.log)
