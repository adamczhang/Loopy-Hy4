# m1-port-recheck: second review of the loop port onto c9e93c74

2026-12-03. A read-only review of the uncommitted diff in `engine/.worktrees/c9e9`, branch `hy4-loop/port-c9e93c74`:
11 modified files and 6 new ones, +1,079/-40. The evidence comes from the code, the fork's docs and the m1-runner's
recorded runs. PORT.md was not used as evidence. Nothing was built or run. Code paths are relative to the c9e9
worktree; runbook lines are `out/m1-porter/gpu-check.md:N`.

## Verdict

- **No blockers.** B1 is fixed properly: λ=0 now runs the repeats, `RADIANCE_LOOP_GRAPH=1` is a controls-only T=1,
  and an arch test pins the relationship between the two graphs. S1, S2 and S3 are fixed. S4 is mostly fixed.
- **Gate 1 is now a meaningful test, but a narrow one.**
  - What it tests: whether the repeats *interfere* with the physical graph.
  - What it cannot test: whether the repeats *compute correctly*, because the exact λ=0 restore hides that by design.
  - The λ>0 cases check only determinism.
- **Three should-fix items, all in the runbook (R1-R3).** They are cheap, and R1 and R2 should go in before the GPU
  lane.

## 1. Status of the first review's findings

| ID | Fixed? | Evidence |
| --- | --- | --- |
| B1 | **yes** | `hyv4flash_loop.h:32`: `enabled()` is now `passes > 1`. `:27,33-34`: a separate `graph` flag drives `graph_on()`/`contains()`. `:62` refuses `GRAPH=1` with `PASSES>1`. `hyv4flash.cpp:1543`: the repeats are appended only when `enabled()`. `r4d_loop_lerp.hip:30` returns the saved input bit for bit at λ==0, by a branch, not arithmetic. `tests/hyv4flash_arch_test.cpp:473-518` checks four things: λ=0 routes `{1,2,1,2}`; it issues exactly one `loop_lerp`; every transient operand issued between `save_prev` and `loop_lerp` is concurrent; and, once the 2 extra ops, 1 extra buffer and the virtual bindings are stripped, the graph hash equals the controls-T=1 graph. gpu-check.md:189-190 and :245 make Gate 1 = `t1-controls` vs `t2-zero`, with 4/4 and 5/5 required. |
| S1 | **yes** | `hyv4flash.cpp:1214-1215` refuses `max_spec > 0` or `kv_resident_blocks > 0` whenever `graph_on()`. The probe reports `draft_depth_fixed=0` and `kv_stream_ok=0` (`:1981,1983`). Covered by `hyv4flash_arch_test.cpp:520`. |
| S2 | **yes** | `hyv4flash_loop.h:54-97`: every key is now parsed even when the loop is off. DAMP rejects leading spaces, trailing junk, ERANGE, non-finite values and values outside [0,1] (`:63-69`). The CORE bounds are enforced when the graph is on or `CORE` is set (`:77-78`). The anchor check fires likewise (`:91-95`). |
| S3 | **yes** | `rad_block_moe_fp8.h:2187-2196`: the replay branch calls `shared_up` and then `side->at(0)` under `use_gud`. New test: `tests/exl3_arch_test.cpp:214` (`test_moe_exl3i_reuse_runs_shared_up`, run at `:877`). |
| S4 | **mostly** | 51 of 57 `-U0` hunks carry a marker, and `declare_loop_replay` (`hyv4flash_engram.h:602`) now sits above the `/* The step's ids…` comment (`:627`). Unmarked: `hyv4flash.cpp:1041` (the `declare_loop_routes` call), `:1428-1433` (`pipe_on` and the `loop_live` loop), `:1743-1752` (the Engram replay branch; the marker is 5 lines above it), `:1983` (`kv_stream_ok`), and `rad_block_moe_fp8.h:2262`. |
| S5 | **mostly** | Every case now runs on the real `code000-tp2-nospec-u3-c9e9.yaml`, and λ=1, T=3, determinism, a mixed batch and all three variants were added. Remaining gaps are R1-R3 below. |
| N1 | partly | The per-translation-unit macro is still there (`hyv4flash.cpp:55-56`). The arch test at `:473` now fails when an operand issued during a repeat is not concurrent, which was the safety net asked for. |
| N2 | **no** | cvec, tgate (including the stateful PID) and taps still fire on every pass (`hyv4flash.cpp:1891,1909`). It is neither documented nor refused. See R4. |
| N3 | partly | Added: the `t_max` vs slots check (`tests/hy4_loop_adapter_parse.py:68`) and "at least one LoRA" (`:116`). Still open: it is not registered in CTest, and 42 layers and Engram layers {1,11,21,31} are hard-coded (`:27,31`). The mapping of the exclusive `core_end` is not written down. |
| N4 | yes | `snapshot()` (gpu-check.md:125-133) records VmHWM and per-card free VRAM before, during and after every case. |

Tests: `out/m1-porter/cpu-ctest-r2.log` ran at 06:25, after the last source edit at 06:10, with 161/162 passing. The
one failure, `cvec_test`, gets EACCES on a hard-coded `/root/.gemini` fixture. It fails the same way in r1 and is
unrelated to the port.

## 2. The new λ=0 / controls code

### (a) Could controls-T=1 and T=2 λ=0 differ in bits without a real repeat bug?

For the Gate 1 workload, I found no confirmed source of a non-bug difference. Each candidate I checked:

- **Graph and launch order.**
  - Controls and T=2 apply the same graph controls (`graph_on()` gates every control, `contains()` sets the same
    tail-0 boundaries and the same unfused core-entry Engram).
  - They mark the same concurrent set (`hyv4flash.cpp:1435`).
  - The physical issue order is identical. T=2 only inserts `save_prev` before pass-1 layer 11 (`:1738`), the repeat
    ops and `loop_lerp` before `t_resid` of pass-1 layer 20 (`:1916`).
  - The arch test confirms that the graphs differ only by those additions.
  - The pass-0 junction into layer 21 is tail-0 in both, so layer 21 recomputes from `h` alone (`entered=false`).
- **Reductions.**
  - Everything runs on one compute stream: `pipe_on`, `cut_on` and attention pieces are off in both modes.
  - The TP2 all-reduce sums two operands, and a+b == b+a holds exactly in floating point.
  - The stock engine is already run-to-run exact for this workload: `smoke-c9e93c74/run`, p1 vs p2, gives 5/5
    identical logprob bits.
- **Expert residency.**
  - With `expert_tiered` and no `deterministic`, the extra route reports from the repeats (MoE reports twice per core
    layer) and the larger KV footprint change heat and the KV/expert-slab loan. So the resident sets will differ.
  - That does not change bits:
    - a non-resident expert is read zero-copy *inside the same GEMM* (`core/place/mover.h:8`);
    - the prefill stager is bit-identical by design (`core/place/stager.h:16`) and is disarmed in both modes anyway;
    - W2, which splits resident and missing experts into separate launches, only acts on decode passes of 16 rows or
      more (GUIDE.md:4876-4878). With `max-num-seqs: 8` and no speculation, it never does.
- **Arena layout.**
  - T=2 adds one PERSIST buffer (`loop.pass_input`, 48 MiB). It cannot alias anything.
  - It might shift offsets only if the planner interleaves PERSIST with transient buffers.
  - I found no kernel whose numerics depend on its address. This is the first thing to suspect if Gate 1 fails (R6).
- **KV pool.**
  - The virtual layers (ids 64+) are bound into the same groups (`kv.cpp:140` counts `g.layers.size()`), so each
    block is larger and the pool has fewer of them.
  - Block ids and addresses may change, but attention reads through the block table, so the bits do not.
  - The Gate 1 prompts (40-52 tokens, ≤256 generated) cannot reach capacity.
- **Scheduling.**
  - Gate 1 sends requests one at a time, so `prefill-interleave: auto` (which is timing-based) and
    `busy-prefill-chunk` never act.
  - The prompts are shorter than one block. The stock run shows `cached_tokens: 0` on rep 2, so no prefix-resume path
    is taken.
- **Stateful steering.**
  - The leaky tgate PID (`rad_block_hc.h:765`) would advance twice per step at T=2 and change later tokens even at
    λ=0.
  - It is declared only with a control vector, and the Gate 1 YAML has none (R4).

### (b) Could they match even though the repeat is broken?

Yes, by construction. At λ=0 the output of pass-1 layer 20 is overwritten with the saved pass-0 stream (bit-exact
branch, `r4d_loop_lerp.hip:30`), so nothing pass 1 computes reaches the stream.

**What survives the restore, and whether it can change the next token in a correct implementation:**

| State written by pass 1 | Affects the next token at λ=0? |
| --- | --- |
| Virtual attention, index and tail KV (ids 64+) | No. Only later repeats read it. |
| Engram history | Not touched. Under `anchor`, `loop_replay` has no `replay_gate`, so it does nothing (`hyv4flash.cpp:1744`, `engram.h:621`). |
| MoE `ecnt` histogram (heat) | No. It only feeds residency (see (a)). |
| MoE scratch, index workspace `m.iw`, `tr.x`/`tr.xn`/`tr.y` | No. Each layer rewrites them before it reads them. |
| tgate PID state | Yes, but only with a control vector (R4). |

**So Gate 1 catches interference bugs.** In a single-sequence decode up to about 300 positions, it would fail on any
of these:

- a repeat that writes *physical* KV, index or tail entries for layers 11-20;
- one that advances the Engram history;
- one that clobbers a buffer read after the core;
- a wrong restore point;
- wrong junction or `entered` state across the boundary.

**Gate 1 is blind to every fault that stays inside pass 1:**

- wrong virtual-KV addressing or positions, or uninitialised virtual KV;
- virtual-layer state missing from the prefix tier or checkpoint restore;
- wrong repeat routing or reuse replay;
- NaN or garbage in the repeat stream;
- a repeat reading a buffer the arena reused. The new liveness assertion covers this in the fake ABI only.

Only the λ>0 cases can see these faults, and they check determinism alone. That catches races and uninitialised
reads, but not a deterministic wrong address. Hence R2 and R3.

### (c) Does gpu-check.md now test Gate 1 meaningfully?

- **The real TP2 YAML: yes.** Every case uses the c9e9 YAML unmodified, with 64K context, 2,048 tokens a batch,
  8 slots and a 4 GiB prefix tier.
- **Gate 1: yes,** as a non-interference test. Controls vs `t2-zero` is required at 4/4 greedy hashes and 5/5 traces,
  and the run greps the exact `damping 0` log line (gpu-check.md:158).
- **Determinism at λ>0 (λ=0.5, λ=1, T=3 at λ=0.5): yes, for sequential short prompts,** and stock is known to pass
  the same check. But rep 2 takes no prefix hit (`cached_tokens: 0`), so it never exercises prefix-tier or checkpoint
  restore of virtual layers.
- **Concurrent batch: present but not attributable.**
  - mixed.py compares rep 1 with rep 2 on `t2-half` only.
  - Batch composition there depends on timing (`prefill-interleave: auto` uses measured step time, and arrivals are
    wall-clock).
  - Rep 2 also takes prefix hits on the long prompts that rep 1 published.
  - Stock has never been run through this check (R2).
- **The 20-35 minute estimate: plausible, and conservative.** My own count:
  - 10 server starts at about 27 s each (`engine/README.md:12`), plus readiness and teardown: about 7-8 min;
  - 4 parity cases at about 820 generated tokens each, at 50-70 tok/s: about 2 min;
  - 3 determinism cases, plus mixed and the smoke cases: about 3-4 min;
  - total about 12-18 min, inside the 42-minute deadline. R2 and R3 add about 5 min.
  - Note: 10 full loads of the 100+ GB container from SERVE in about 20 minutes is the heaviest read pattern SERVE
    has seen. The per-case temperature check is the right guard (see R5).

## 3. Findings (most important first)

### R1 · should-fix · one failing case cancels the rest of the GPU lane
- Where: gpu-check.md:101 runs every case in a single `bash -euo pipefail`. Each `run_case` aborts on:
  - a failing mixed.py assertion (:96-97);
  - a `grep` that finds nothing (:155-159);
  - the temperature check (:142);
  - any `bounded` timeout.
- Failure scenario: `t2-half` (case 5 of 10) fails mixed.py because two runs batched differently. Then `t2-one`,
  `t3-half` and all three variants never run, and the verdict script aborts on missing files. The whole lane goes for
  one flaky check.
- Fix:
  - wrap each case as `run_case … || echo "$name" >> "$ART/failed"` (with `stop_rad` in the failure path);
  - run the mixed suite last;
  - have the verdict report `failed` and skip the missing cases instead of crashing.

### R2 · should-fix · the mixed and resume checks have no null control
- Where: gpu-check.md:191 and mixed.py :86-97. The check runs only on `t2-half`, and it mixes two separate questions:
  whether batching is timing-invariant, and whether virtual layers survive prefix-tier or checkpoint restore (rep 2
  hits the cache on the 2-3K-token prompts and resumes at the 1,984-token checkpoint).
- Failure scenario: the stock engine is not timing-invariant under `prefill-interleave: auto`, so `t2-half` fails.
  Nobody can then tell whether the loop or the engine caused it. The opposite also happens: a real virtual-KV restore
  bug looks the same as timing noise.
- Fix:
  1. Also run `mixed` on `t1-controls` (about 1.5 min). Count a `t2-half` mismatch as a loop finding only if the
     controls pass.
  2. Add a sequential resume pair on both `t1-controls` and `t2-half`. Send one prompt of more than 4K tokens twice,
     one request at a time, with logprobs. Assert `cached_tokens > 0` on the second request, then require identical
     logprob bits. This isolates whether virtual layers are covered by the prefix tier and checkpoints. λ=0 masks that
     path, and the G0 prompts never reach it.

### R3 · should-fix (before λ>0 results are trusted; not a Gate 1 condition) · no check that the repeat is *correct*
- Failure scenario: the repeat writes virtual KV at position p but reads it back at a shifted position, or reads
  another slot's block.
  - λ=0 hides it.
  - Determinism passes, because the wrong address is the same every run.
  - The untrained sweep then measures a broken loop.
- Fix (cheap, needs no reference model): use teacher-forced consistency.
  1. For each `t2-half` and `t1-controls` greedy G0 output G, resubmit prompt + G[:k] for k ∈ {16, 64, 120}, with
     `max_tokens=1` and logprobs.
  2. Check that the returned top token equals G[k].
  3. Require T=2's agreement rate to be within one miss of the controls' rate.

  Decode writes virtual KV one token at a time, while the re-prefill writes it in bulk, so an addressing bug breaks
  their agreement.

### R4 · nit (becomes should-fix if steering is ever combined with the loop) · the PID state leaks across the restore
- Where: `hyv4flash.cpp:1891,1909`. The rolling-window leaky PID (`rad_block_hc.h:765-767`) and cvec run on every
  pass.
- Failure scenario: a YAML with a tgate control vector and T=2 λ=0. The PID state advances in pass 1, survives the
  restore and changes later tokens, so the run is not bit-identical to controls.
- Fix: refuse `ctx->cvec` when `graph_on()`, next to the calibration refusal at `:1216`, or gate these steps to
  `iteration.pass == 0`.

### R5 · nit · the temperature check aborts instead of pausing
- Where: gpu-check.md:141-142, `[ "$(maxtemp)" -lt 81 ]` under `set -e`.
- Failure scenario: SERVE warms up past 81 °C after a few back-to-back 100 GB loads, and the lane dies part-way
  through. The rule is to pause and resume once at or below 75 °C.
- Fix: `while [ "$(maxtemp)" -ge 81 ]; do temps; sleep 60; done`, plus a wait-until-75 loop. Keep the deadline check.

### R6 · nit · controls mode does not say it is on, and its arena differs by one buffer
- **No log line.** `declare_loop`'s `rad_note` (`hyv4flash.cpp:1179`) runs only when `enabled()`. `t1-controls`
  greps nothing (gpu-check.md:157-160), so a lost `RADIANCE_LOOP_GRAPH` would make Gate 1 compare stock with T=2.
  That gives a false fail, not a false pass. Fix: add a one-line note for graph-only mode and grep it.
- **One extra buffer.** If Gate 1 ever fails while every interference check looks clean, the first suspect is the
  extra PERSIST `loop.pass_input`. Optionally declare it in controls mode too, so the two plans match exactly.

### R7 · nit · residual S4 and N3 items
- S4: add markers to the five unmarked hunks listed in section 1.
- N3: register `hy4_loop_adapter_parse.py` in CTest (skipped when the fixtures are missing), or record why not.

## Report

```
STATUS: done — recheck complete; 0 blockers, 3 should-fix (all runbook), 4 nits
RESULT: B1 fixed (λ=0 runs repeats, GRAPH=1 controls-only T=1, arch test pins graph = controls + 2 ops + 1 buf); S1, S2, S3 yes; S4 51/57 hunks marked; S5 mostly.
        Gate 1 is a sound non-interference test on the real TP2 YAML. No non-bug bit divergence found (residency is zero-copy and bit-identical, W2 inert at ≤8 seqs, TP2 sum commutative, sequential prompts).
        λ=0 masks every fault confined to pass 1 (virtual KV addressing, restore coverage, routing); λ>0 checks only determinism.
        Should-fix: R1 one failure aborts the lane; R2 mixed/resume checks lack a controls run; R3 no repeat-correctness check (teacher-forced).
        20-35 min estimate plausible (I count ~12-18 min); R2+R3 add ~5 min.
FILES: out/m1-port-recheck/RECHECK.md
DIFF: n/a (read-only review)
ASK: PM — add R1 and R2 to gpu-check.md before the lane (cheap); run R3 before trusting λ>0 sweeps.
```
