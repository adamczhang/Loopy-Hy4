# m1-port-review: loop port onto c9e93c74

2026-12-03. Read-only review of the uncommitted diff in `engine/.worktrees/c9e9` (branch `hy4-loop/port-c9e93c74`,
10 modified + 6 new files) against path A (`git diff b279a48 2178b49 -- plugin`). Nothing was built or run.
Paths below are relative to the c9e9 worktree.

## Verdict

The loop-off path is clean (claim 1 holds at the code level). Claim 2 also holds, but only because the port turns
the loop off entirely at λ=0, so the Gate 1 run as written tests nothing. That is the one blocker. The other
findings are should-fix or nit.

## Findings (most important first)

### B1 · blocker · Gate 1 is vacuous: λ=0 turns the loop off entirely
- `arch/hyv4flash/hyv4flash_loop.h:30`: `enabled()` is `passes > 1 && damp > 0.0f`. In path A it was `passes > 1`.
  At T=2, λ=0 the declare, schedule and probe are the stock graph: no repeats, no virtual KV, no lerp.
  `tests/hyv4flash_arch_test.cpp:463` even asserts that the T=2/λ=0 graph hash equals stock.
- Failure scenario: say a repeat clobbers shared state: virtual KV aliasing a physical layer, MoE scratch or the
  `ecnt` row, Engram history, indexer tail, or an arena buffer the liveness tracking missed. Then `t2-zero` in
  gpu-check.md:73 still passes 4/4 hashes and 5/5 traces, because it is just a second T=1 run. Gate 1 then reports a
  pass that says nothing about the repeat machinery. That machinery is exactly what the λ>0 pilot and sweep depend on.
  The run doesn't even grep for a loop log line, and at λ=0 there is no `Hy4 loop:` note to grep for.
- Probable reason for the change: with the loop on, the graph also changes outside the repeats. The Engram (F27) at
  layer 11 becomes unfused, the 20→21 junction becomes tail-0 plus a separate norm, and last-layer compaction, tail
  meta, the pipelined prefill and the attention pieces are all turned off. So "T=2 λ=0 vs stock T=1" would likely
  differ in bits even if the repeats were perfect.
- Fix:
  1. Restore path A's semantics: λ=0 runs the repeats. The kernel already returns the saved input bit-exactly at
     λ==0 (`r4d_loop_lerp.hip:30`).
  2. Add a controls-only switch (e.g. `RADIANCE_LOOP_GRAPH=1` with `PASSES=1`). It applies every loop graph control
     (the `enabled()` guards: tail-0 boundaries, unfused core-entry Engram, no DFly, no pipe or cut, no compaction or
     tail meta, shape probe off, concurrent liveness) but issues no repeats.
  3. Make Gate 1 = controls-T=1 vs T=2 λ=0 (bit-identical required), and G0 = stock vs plain T=1. Optionally also
     record controls-T=1 vs stock, to show how much the controls alone move the output.
  4. Change the arch test so λ=0 is expected to declare the repeats.

### S1 · should-fix · path A's speculation refusal was dropped
- `arch/hyv4flash/hyv4flash.cpp:1215-1218, 1507, 1977`: path A refused `max_spec > 0` and `kv_resident_blocks > 0`
  when the loop was on. The port instead silently drops DFly (`dfly = !m.loop.enabled() && …`) and reports
  `draft_depth_fixed = 0`.
- Failure scenario: a YAML with `num-speculative-tokens > 0` and the loop on. Either the step fails at the first
  draft pass (`hyv4flash: a drafter pass, and DFly2 is not served`), or a model-free drafter (suffix) runs verify
  steps whose rollback of the virtual-layer indexer tail state was never tested.
- Fix: refuse at declare, as path A did. `kv_stream_ok = 0` already covers resident KV.

### S2 · should-fix · loop settings are only validated when the loop is on
- `hyv4flash_loop.h:54-67`: once `enabled()` is false, which now includes λ=0, `CORE`, `MODE`, `ROUTE` and `ENGRAM`
  are never parsed.
- Also, `strtof` underflow (`DAMP=1e-50` gives 0, with ERANGE unchecked) silently elides the loop. Leading spaces
  are also accepted.
- Failure scenario: `RADIANCE_LOOP_CORE=11-50` or `ENGRAM=ancor` with λ=0 "passes" Gate 1. The λ>0 run then refuses,
  or runs a different core than the gate covered.
- Fix: validate every `RADIANCE_LOOP_*` value whenever `PASSES > 1` or any loop variable is set, and reject ERANGE.

### S3 · should-fix (latent; not hit by u3) · route=reuse skips the shared expert's up projection on the EXL3i path
- `arch/common/rad_block_moe_fp8.h:2187-2192`: the replay branch calls only `side->at(0)` under `use_gud`. Every other
  `use_gud` branch also calls `shared_up(...)`. Then `gq_sh.step` at about line 2277 reads `w.sgu`.
- Failure scenario: an EXL3i-expert container (format 15), `RADIANCE_LOOP_ROUTE=reuse`, a model with a shared expert,
  and rows ≤ `EXL3I_MOE_GUD_MAX_M`. The shared arm then reads stale `w.sgu`/`sgate` from the previous MoE layer:
  wrong output with no error. u3 uses IQR experts (format 11), so `use_gud` is false there and G0 is unaffected.
- Fix: in the replay branch, add `if (use_gud) { if (shared) shared_up(c_, T, r0, rows, false); if (side) side->at(0); }`.
  The fake-ABI test covers neither `use_gud` nor `shared` under reuse.

### S4 · should-fix · most edits are unmarked, which hurts rebase durability
- 34 of about 45 hunks have no `// hy4-loop:` marker. Among them:
  - `hyv4flash.cpp`: the `cut_on`, `may_compact`, `pack_h`, `pipe_on`, final `j_end`, `dfly`, tail-meta and lerp-issue
    hunks, and probe `kv_stream_ok`.
  - `rad_block_moe_fp8.h`: all five `pass()` hunks and the `w2_pass` line.
  - `hyv4flash_moe.h:709` (`t_logits`), `hyv4flash_engram.h:734` (the save in `step`).
  - The `r4d_rows.cpp` SCHEMA and kKernels rows, `r4d_plugin.h`, and both CMake files.
- `declare_loop_replay` was also inserted between `step()`'s doc comment (`/* The step's ids… */`) and `step()`
  (`hyv4flash_engram.h:601-604`), which detaches that comment.
- PORT.md maps functions, not hunks.
- Fix: put a marker on every hunk. Most are one guarded condition, so a trailing `// hy4-loop` is enough. Move the
  new functions above the comment.

### S5 · should-fix · gpu-check.md covers less than its labels claim (see the runbook section)

### N1 · nit · the macro redirect is per-translation-unit
`hyv4flash.cpp:55` `#define rad_op_reads` rewrites inline code in `rad_block_moe_fp8.h` and `rad_block_hc.h`, and
`tests/exl3_arch_test.cpp` and `host_experts_test.cpp` include the same headers without it. This is an ODR mismatch,
though harmless today because `hyv4flash.cpp` is the only production translation unit. If a second translation unit
ever links those inlines, the linker may pick the untracked copy, and the liveness tracking is then silently lost at
λ>0. Prefer explicit helper calls, or add a test that fails when a core op's operand is not marked concurrent.

### N2 · nit · control vectors and taps fire on every pass
`hyv4flash.cpp:1893-1911`: in core layers, cvec, tgate and taps run on every pass, so steering is applied T times
and tap dumps are overwritten. Document this or gate it to pass 0.

### N3 · nit · adapter parse test gaps
`tests/hy4_loop_adapter_parse.py`:
- It is not registered in CTest.
- It hard-codes 42 layers and Engram layers {1, 11, 21, 31}.
- Every LoRA module is optional, so a file with no LoRAs at all passes.
- It doesn't check `t_max` against the pass-slot count.
- The sidecar's `core_end` is exclusive (21) while `RADIANCE_LOOP_CORE` is inclusive (11-20). The contract allows
  this, but record the mapping where the loader will go.

### N4 · nit · memory
- No host-side activation or weight copies were found. Every loop buffer is a GPU `PERSIST` buffer:
  - `loop_prev`: T×12288 BF16, 48 MiB at 2048 tokens.
  - Engram `every`: about 72 MiB per core Engram.
  - Route ids/weights: T×k.
- Each extra pass adds 10/42 of the attention, index and tail KV.
- `rad_buf_concurrent` on every core operand makes those buffers live for the whole program (the SDK doc says about
  220 MiB for all buffers), and arena levels are off.
- Capture VmHWM and the GPU free memory in the positive run. The runbook's `mem_snap` does this.

## Checked and found sound

- **Loop-off path (claim 1).** Every new branch is guarded by `enabled()`, `contains()` or a null handle. The always-on
  differences are:
  - the macro redirect, which passes straight through with no scope;
  - a few new struct members;
  - the `j_end` condition, rewritten into an equivalent form;
  - the probe expressions, equivalent when off;
  - a new `loop_lerp` kernel row, which the stock graph never declares.
- **Repeats.** KV, index and tail use virtual layer ids 64+ in the same groups. The core maps sparse ids through
  `layer_slot`, so repeats write their own storage at the same positions; nothing is appended or overwritten.
  Engram history advances only in pass 0. `anchor` replays nothing. MoE fresh routing recomputes into scratch that
  each layer rewrites. W2 is off for repeats. The prefill stager is disarmed (`shape_probe_ok = 0`). Expert prefetch
  isn't wired in hyv4flash (`xp_next` is never set). The file stager re-reads a layer on a backward jump
  (`stager.cpp:626-631`), which costs speed but not correctness. The heat engine sees core layers twice, which only
  affects placement.
- **Layer bounds.** The core is 0-based and inclusive in the environment (end is exclusive internally). Tail-0
  boundaries sit at entry and exit. Junctions inside the core keep their fused tails in every pass.
- **TP.** The traversal comes from the environment and is identical on every rank. The liveness set is a `std::set`,
  so its order is deterministic. Each repeat issues the same junction all-reduces on every rank. The fake-ABI lint
  covers TP1/2/4.
- **Batching.** The lerp and `save_prev` row counts match (compaction is off, so `rows.n == T`). The tape replays the
  same issue sequence. At λ>0 the pipelined prefill, attention pieces, compaction, DFly and KV streaming are
  explicitly off. Apart from B1/S2 there is no silent fallback to T=1.

## Does gpu-check.md test claims 1 and 2?

- **Claim 1: yes, for one configuration.** `t1` compares 4 greedy hashes and 5 G0 traces against the recorded
  c9e93c74 run on the same YAML.
  - Misses: the loop variables are exported in every case, so the not-configured path is never run (it is trivially
    the same code, though).
  - Misses: no concurrent or mixed decode+prefill batches.
- **Claim 2: no.** `t2-zero` (λ=0) runs the stock graph (B1). It is a repeat of `t1` and proves nothing about the
  repeats.
- **`t2-positive`** only checks that requests finish, and it runs on a different, shrunken YAML. It misses:
  - asserting that the two `--reps` match (determinism; this would catch uninitialised virtual KV or a race);
  - λ=1 (no `save_prev` or lerp: a separate code path);
  - T=3;
  - `MODE=layer`, `ROUTE=reuse` and `ENGRAM=every`;
  - concurrent sequences and prefix-cache hits (cache size 0);
  - any check of rank symmetry beyond "no hang".
- Add a controls-T=1 vs T=2 λ=0 pair once B1 is fixed. Until then, Gate 1 cannot be meaningfully run.

## Report

```
STATUS: done — review complete; 1 blocker, 5 should-fix, 4 nits
RESULT: Claim 1 (loop off = stock) holds in code; gpu-check t1 tests it for the TP2 nospec YAML.
        Claim 2 holds only by construction: enabled() requires damp>0 (hyv4flash_loop.h:30), so T=2 λ=0 is the stock
        graph and Gate 1 (t2-zero) tests no repeat machinery. Blocker: restore path A's λ=0 repeats and add a controls-only T=1 reference.
        Should-fix: path A's speculation refusal dropped; loop settings not validated at λ=0; reuse+EXL3i skips shared_up (not u3); 34/45 hunks unmarked.
        TP, KV virtual ids, Engram anchor, MoE fresh routing, stagers and memory (GPU only, no host copies) look sound.
FILES: out/m1-port-review/REVIEW.md
DIFF: n/a (read-only review)
ASK: PM to decide B1: λ=0-runs-repeats + controls-only reference (recommended), or accept G0-only and run no Gate 1.
```
