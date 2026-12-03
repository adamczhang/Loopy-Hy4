# Review: speculative decoding with the loop (`hy4-loop/spec`, uncommitted, off `8452620`), 2026-12-03

Reviewer: loop-spec-review (Opus 5.5). Read-only: no edits, no GPU, no servers, no build. I ran the existing
`build-spec` test binaries (each under a second) and wrote their output to my scratchpad.

**Verdict: fix first, in the GPU driver only. The plugin diff is sound: go for the code as it stands.**
- The 4 hunks in `hyv4flash.cpp` are correct and leave the loop-off path unchanged.
- The GPU check as written would fail one case by construction (B1).
- It also never reaches the context lengths where the indexer and sliding-window rollback matter (B2).
- Both fixes go in `spec-check.sh` and `verdict-spec.py`. No plugin change is needed.

Paths: `P` = `keptn/.worktrees/spec/plugins/hyv4flash_exl3`, `S` = `plan/hy4-m2-m3/out/loop-spec/scripts`,
`R` = `/run/media/adam-zhang/LAB/Projects/Radiance` (stock, read-only).

## Answers to the brief's questions

### 1. What the drafter reads: confirmed

- DFly2 takes only the token embedding, the head, `final_hidden`, `kv_sparse` and the index wire (`P/hyv4flash.cpp:1371`).
- Its header says the query pass writes latent rows of layers Lkv only, and nothing else of the trunk (`P/hyv4flash_dfly.h:25-31`).
- The m350 container's string table holds one value for `dfly_target_kv_layers` and `dfly_target_index_layer`: `25 29 33 37 41`. Every one lies outside core 11-20.
- Snapshots are keyed by the **real** layer index: `m.df.snaps((int)i)` and `snap_step(c, (int)i, …)` at `P/hyv4flash.cpp:1647-1653`. `snap_of(l)` is null for core layers.
  - So virtual passes never take or clear a snapshot.
  - The one clear (`op_zero`) fires only on `snap.front()`, which is layer 25 (`P/hyv4flash_dfly.h:295`).
- At T=2 and T=3 the drafter reads the post-loop state, which is correct:
  - `final_hidden` is written once, after the final norm, at `P/hyv4flash.cpp:1755`.
  - Layers 25-41 run once a step, on the looped stream.
- **Guard (`P/hyv4flash.cpp:1122-1128`):** it runs after `configure`, which is where `served = why.empty()` is set (`dfly.h:209`).
  - `refuse` clears `served`, and nothing sets it back.
  - `final_hidden` then becomes TRANSIENT and `rad_declare_drafter` is skipped (`dfly.h:1118-1128`). The engine falls back to prompt lookup.
  - The guard checks itself: if a target were ever inside the core, every DFly2 case fails with `dfly2-not-served`.

### 2. Rollback: correct by construction, but not executed on CPU

- **Virtual layers** (`P/hyv4flash.cpp:1048-1058`):
  - Each one binds its own instance in the same latent, index and tail groups (`rad_bind_layer_kv`, which gives one state instance per bound layer: `R/abi/rad_builder.h:552`).
  - So per-pass KV slots, block tables, `seqused` and state slots follow the real layer's positional addressing.
- **Chain rollback is positional:** no `tree_compact`; that handles tree verify only (`R/core/engine_draft.cpp:324-350`).
- **Indexer tail:** a `RAD_KV_LINEAR` ring of `ix_pool + max_spec` rows (`P/hyv4flash_indexer.h:73`, `P/hyv4flash.cpp:889-897`). Its size is per group, so the virtual tails get the same ring.
- **Engram CONV history:** not bound to virtual layers. `eg.step` runs on pass 0 only; later passes run `loop_replay` (`P/hyv4flash.cpp:1593-1599`). Its window is the core's `width-1 + n_spec` (`R/core/mem/kv.cpp:188-192`).
- **Loop scratch:** `loop.pass_input`, `loop.route.*` and `loop.eg.*` are written and read within one step.
- **Multi-row verify:** it uses the same `batch` (positions, `cu_seqlens`, causal rows) on every pass, and `tail_meta = 0` means no compaction.
- **Nothing I found lives past the step** except the positional caches, which the next step rewrites.

### 3. Refusals: correct; one scope note

- **What is refused:** KV streaming, i8 KV (now also without speculation) and `--draft-coupling` with speculation are refused under `graph_on()` (`P/hyv4flash.cpp:1106-1111`). DFly2 is declined when a core layer is a target.
- **Already off under the loop:** pipe and cut (`:793`, `:1302`) and the shape probe (`:1813`).
- **Tree verify:** Hy4 declares no tree drafter, so there is nothing to refuse.
- **Nothing else needs refusing** for the untrained loop.
- **For the trained adapter (later):** see N4.

### 4. Loop off unchanged: yes

- Hunks 3 and 4 restore stock text exactly.
- Hunks 1 and 2 are gated by `graph_on()` or `contains()`, and `contains()` is false when the loop is off (`P/hyv4flash_loop.h:34`).
- I re-ran `hy4_loop_spec_stock` against `hy4_loop_spec_test --fingerprint`: identical on all 7 rank lines. Exit codes: `hy4_loop_spec_test` 0, `hy4_loop_graph_test` 0.
- The fingerprint would catch a loop-off change, but only on the 4-layer fixture. For m350-only paths (pipe, junctions, quantised linears), it is the gating by inspection, plus GPU (A) `off-spec`, that proves it.

### 5. Gate S design: the idea is sound, the coverage is not

- **The bar:** holding the loop to stock's own spec-on/off agreement is the right idea, and the comparison is shape-fair.
  - Every probe is 1 client.
  - Gate 1's stock run used the same YAML except `num-speculative-tokens` (diffed).
  - So the M4 effect of 1 vs 8 clients does not enter.
- **The weak points** are the bar's form and the coverage: see S2 and B2.
- **The real rollback detector is refeed**, not the greedy bar:
  - Refeed compares tokens generated through the verify path with a clean prefill's argmax (`m1-runner/gate1/scripts/checks.py:57-81`).
  - That makes the sabotage run meaningful for gross rollback bugs.
- **Where the (B) evidence comes from:** `t2-zero-spec` proves nothing about virtual-KV rollback. At λ=0 the repeat pass's output is discarded, so its caches never reach a token. Only the λ=0.5 cases test it (N6).
- **Driver checks:**
  - stock binary ✓
  - `.home-spec` and `.home-stock` ✓ (`hyv4flash.so` is a regular file, so `cp` does not write through a symlink)
  - card check 03/09 by torch plus the server log ✓
  - servers stopped by `stop_rad` on each case and on EXIT ✓
  - nothing written into stock Radiance ✓: the `.rkb` symlink targets are unchanged since 2026-11-29. `R` has untracked `ours.txt` and `radiance.txt` from 2026-12-02; they predate this work.
  - heavy lock: not self-enforced (S4)

### 6. Tests: they check rollback's preconditions, not rollback

- **What the 8 tests check:**
  - virtual vs real KV-op signatures (slots, tables, positions, accepted counts) on decode, verify and mixed steps at T=2 and T=3, TP1/2/4
  - scratch written before it is read
  - the drafter touches only layer 3
  - the decline and the refusals
- **What they do not do:** no test steps a verify, applies an acceptance count, and steps again. The fakes do not model the block manager. "Rollback tests" in PORT.md overstates it; "rollback by construction (addressing tests)" is accurate.
- **The broken-plugin controls** (`mutations.py`) do show the four checks can fail.
- **A gap:** `kv_signatures` skips Engram CONV ops (`tests/loop_spec_test.cpp:217`). No check says the history advances exactly once a step under the loop (S3).

## Findings

### Blockers (GPU driver; fix before running Gate S)

**B1. `t2-half-ngram` cannot start, so (B) fails by construction.**
- **Cause:** `S/tp2-m350-ngram-loop.yaml:13` sets `spec-ngram: 5`, and `S/spec-check.sh:35` unsets `RADIANCE_HY4_DFLY`.
  - With `--spec-ngram`, stock sets `draft_head_off` (`R/core/engine_bringup.cpp:1098`). keptn's plugin never reads it: `rad_ctx_draft_head` and `draft_head_off` appear nowhere in `P/`.
  - So DFly2 is declared and served (`P/hyv4flash.cpp:1368`), and the engine refuses to start: "--spec-ngram drafts by prompt lookup alone, and this container declares the draft head" (`R/core/engine_bringup.cpp:1885-1890`).
  - `dfly.h:51-52` says as much: `RADIANCE_HY4_DFLY=0` is what "--spec-ngram needs".
  - `verdict-spec.py:100` makes the ngram refeed a required (B) item. `misses()` then returns None, so (B) FAILs.
- **Fix:** add `RADIANCE_HY4_DFLY=0` to that case at `spec-check.sh:114`. Assert that `spec-line.txt` shows "prompt lookup only". Alternatively, make the ngram case informational in the verdict.
- This is a stock r3.2 limitation, not a loop bug.

**B2. No case gets past the window (512) or the dense limit (2048), so the indexer and ring rollback under the loop is never exercised.**
- **Prompt lengths:**
  - G0 prompts are 80-137 characters, the greedy outputs 8-32 tokens, and refeed generates at most 128 or 256 tokens.
  - `code000-probe` c1 is a 73-token prompt plus 256 tokens.
  - m350 reports "window 512, dense to 2048 keys".
- **Consequences:**
  - `p.select` stays false (`P/hyv4flash.cpp:1445`), so no qsa selection runs through a virtual sparse layer and the pooled-key scorer is never read.
  - DFly2's selection snapshots are all "dense".
  - The sliding ring never wraps.
- These are exactly the states DESIGN §1-2 argue are rolled back. As written, Gate S would pass with a pooled-key or ring rollback bug.
- **Fix:** add a long-context leg using the probe's `pf6` prompt (about 6.7K tokens of tree source, `m1-runner/reference/tools/probe.py:456`) or a 3-4K-token prompt, with 256 greedy tokens:
  - `stock-spec`, then `t2-half-off`, `t2-half-spec` and `t2-half-sabotage`
  - greedy text, plus refeed at k ∈ {1, 64, 128, 200, 255}
  - Each refeed is one ~6.7K prefill, a few seconds each.
- This covers the selection, the ring wrap, the pooled groups closed by rejected rows, and DFly2's sparse snapshots.

### Should-fix

**S1. The default flips for loop-on servers.**
- The probe now offers DFly2 at depth 5 under the loop (`P/hyv4flash.cpp:1797`). A loop config without `num-speculative-tokens` therefore speculates where it used to run plain decode.
- Gate 1's YAMLs pin `0`. Some others in the plan, such as `out/m3-triton/desk-*/engine.yaml`, omit the key; today they are loop-off.
- Any loop-on data collection, M4 eval, or `kld-record` run built from them would silently switch to verify steps.
- **Fix:** pin `num-speculative-tokens` in every loop YAML, and say this in PORT.md's behaviour section.

**S2. The verdict bar is weak.**
- **Count, not prompt:** `verdict-spec.py:92` checks `m[0] >= bar`, so a loop case could lose a different prompt than stock did and still pass.
- **Thin coverage:** there are only 4 short greedy texts, about 30 verify steps each.
- **Fix:**
  - Compare per prompt.
  - For each divergence, record the first diverging position and the top-2 logprob margin there. A near-tie is band noise; a clear margin is a FAIL.
  - Add a `stock-sabotage` case. Then hold `t2-half-sabotage` vs `t2-half-spec` to stock's sabotage-vs-spec agreement. Both sides run 6-row verifies throughout, so that comparison is shape-matched.

**S3. Tests: Engram history count, and wording.**
- Add a check that the number of CONV-touching issues per step under the loop equals the controls' (one Engram history advance a step).
- In PORT.md and DESIGN.md, change "rollback tests" to "addressing tests (rollback by construction)". The GPU sabotage run plus B2 is the executed rollback test.

**S4. `spec-check.sh` trusts its caller for the heavy lock.**
- Lines 20-21 overwrite `heavy.holder` even when the script runs without `flock`, which would clobber the PM's holder note.
- **Fix:** self-wrap, `[ "${HELD:-}" ] || exec env HELD=1 flock -x "$L/heavy.lock" "$0" "$@"`.
- Also add a `pgrep -fa bin/radiance` → stop check. Today it is only in gpu-check.md.

### Nits

- **N1.** The decline loop calls `refuse` up to 10 times (harmless: the first reason stands). `break` after the first hit.
- **N2.** When a core layer is a target, the probe still offers `draft_depth 5`, fixed. Prompt lookup then runs at depth 5. That is fine; note it in DESIGN.
- **N3.** Only TP2 is checked on GPU. TP1 and TP4 are covered on CPU only. This is acceptable for the pilot, which runs TP1 on an MI300X: but **the pilot is TP1**, so run one TP1 `t2-half-spec` + refeed on HIP 0 before cloud work.
- **N4.** When the trained adapter lands (gate, mixers, LoRA), its per-step buffers must be named `loop.*` for `scratch_written_first` to cover them. Re-run Gate S with the adapter loaded.
- **N5.** DESIGN §3's speed estimates assume unchanged acceptance; label them upper bounds. A verify pays the core T times on 6 rows.
- **N6.** State in gpu-check.md that (A) `t2-zero-spec` does not test virtual-KV rollback (λ=0 discards the repeat output), so (B) carries that evidence.

## What I checked and did not

- **Checked:**
  - the diff and the untracked test
  - DESIGN, PORT, gpu-check, the scripts and the verdict
  - the plugin's step, declare_loop, dfly, indexer and Engram paths
  - stock core spec handling (`engine_bringup.cpp`, `engine_draft.cpp`, `mem/kv.cpp`, `sched/batch.cpp`)
  - the container's target layers, and Gate 1's prompt lengths
- **Re-ran:** the prebuilt `hy4_loop_spec_test`, `hy4_loop_spec_stock` and `hy4_loop_graph_test`.
- **Not done:** no rebuild, no new mutations, no GPU.
