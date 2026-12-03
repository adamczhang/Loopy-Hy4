# parity-review, Part 1: review of the parity OOM fix

Reviewed 2026-12-03 by reading only. Diff: worktree `t3-b4da79af-18c611660bdfa03e` against `3cf3d79` (7 files changed, +247/−37, plus the new untracked `trainer/tests/test_expert_staging.py`). The fixer's logs are in `out/parity-fix/`. I did not re-run the tests against the base commit because the heavy lock was held by Gate S the whole time, so check 3 below is verified by reading the code. Paths below are relative to `trainer/`.

**Verdict: commit.** I found no blockers. There are two should-fix items, and both can wait until the MI300X preflight.

## 1. The "parity" phase, per-layer staging and LRU eviction: correct

- **The parity build loads no layers.** `_loads_layer_at_build` returns False for "parity" (`src/loop_trainer/hy4_rad.py:197-205`), and `_build_backend` uses it (`:238`). At the base commit, "parity" fell into the `i >= core_start` (train) branch. That loaded layers 11-41 and staged 52 GB of banks, which caused the OOM. `load_hy4_rad` still rejects "parity" (`:270`), so the only way into that phase is the harness.
- **Staging and freeing per layer is correct.**
  - Before the layer loop, the harness refuses any registered bank (`tools/m350_parity.py:286`).
  - Before each layer, it refuses any bank that is still staged or registered (`:302`).
  - After each layer it calls `experts.release()` (`:450`) and refuses any leftovers (`:451`).
  - It also refuses a peak above one layer's banks (`:446`).
  - The run confirms it: the reserved peak was 11.96 GB, and the staged peak was 1.90 GB, which is the largest single layer.
  - `release` evicts the bank, drops the host copy, and clears `_entry_bank` (`src/loop_trainer/rad_triton.py:317-327`).
- **Eviction cannot take a bank that is in use.**
  - `lease` moves the leased keys to the MRU end and skips them when evicting (`other not in keys`, `rad_triton.py:254`).
  - `decode_hits` leases gate/up and down together (`:336`) before it takes the plane references.
  - `decode_into` leases one bank and then decodes straight into `out` (`:359`). An eviction later in the layer only affects packed planes that have already been consumed.
  - Evicted device memory goes back to the caching allocator. Everything runs on one stream, so stream order means an in-flight kernel finishes before that memory is reused.
  - A lease larger than the budget still stages, alone, and the test covers that case.
  - I found no leak path: `staged_bytes` is decremented only in `evict`, and `release` always evicts first.
- **Pinned host copies:**
  - They exist only when `budget_bytes` is set (`rad_triton.py:274-283`). The parity run and the MI300X config leave it unset, so they have none.
  - The local train check does have them: one pinned copy for every bank ever leased, held until `release`. That is 14.4 GB, documented in the RUNBOOK.
  - The `.rad` mmap page cache is reclaimable, so this does not strictly double host RAM. It is 14.4 GB of locked memory on top of it, though. See S2.

## 2. Other phases compared with 3cf3d79: the steady state is the same, and the timing of staging moved

With `rad_expert_stage_gb` unset (MI300X config, cli training), every bank stays resident once leased. That is the same resident set as before (52 GB for layers 11-41), and `cache` / `train` / `online` load the same layers (the test asserts this for all 42 layers). `contains()` now means "registered" (`rad_triton.py:329`), and `decode_into` leases on demand, so the result matches the old "staged" check once leasing happens.

The difference is when staging happens. `RadExperts.__init__` now only registers (`rad_weights.py:264-265`), so the banks are copied to the device during the first decode, not at load. See S1.

## 3. Do the guards and tests fail without the fix? Yes, verified by reading

- **`test_m350_parity_build_reads_no_decoder_layer` (`tests/test_rad.py:299`)** is the real behavioural guard. At the base commit, "parity" loads `blk.11..41` (reads named `blk.*` that are not Engram, plus `RadExperts` instances), so both of its asserts fail.
  - It needs `HY4_M350_RAD` (`:33-36`). Without that variable it skips silently, which is N2.
- **The four tests in `test_expert_staging.py`** fail at the base commit at import (`_loads_layer_at_build` does not exist there). That is unavoidable for a new API. Their assertions do pin the new behaviour:
  - registration stages nothing;
  - the byte totals add up;
  - LRU order holds and the stage count is 10;
  - a re-staged bank is identical to the original;
  - release frees everything.
- **The harness runtime guards** (`m350_parity.py:286,302,446,451`) would have stopped the old build as soon as it registered a bank. Registering costs no device memory, so this happens before any OOM.

## 4. `m350_train_check.py` and `cli.py`: nothing is changed silently, but two numbers mean something new

- **`cli.py` `_stage_bytes`** returns None when the key is absent, so behaviour is the same as at the base commit unless a config sets `rad_expert_stage_gb`. No config sets it.
- **The local T=3 check now defaults to a 4 GB staging budget** (`tools/m350_train_check.py:127-129`). The budget is printed in the JSON (`expert_stage_budget_bytes`) and documented in the RUNBOOK. What the check measures is unchanged:
  - T=1 is bit-exact;
  - loss and gradient norms are finite and non-zero;
  - reserved memory is under 30 GB.
- **The full-model path is unchanged** unless `--stage-gb` or the config sets a budget.
- **Comparability:** local `tokens_per_second` (28) now includes 227 GB of re-staging, while `decode_share` (0.31) excludes it (the lease is outside `timing`, `rad_weights.py:118`). Neither number can be compared with a run that had no budget. The RUNBOOK says both are "diagnostic only", and neither is gated for local runs. That is acceptable.

## Findings

| # | Rank | Finding | Fix |
|---|---|---|---|
| S1 | should-fix | With no budget, banks now stage on the first decode, not at load. On the MI300X that moves 52 GB of host-to-device traffic into the first training step and interleaves bank allocations with that step's activations. The resident set is the same, but the allocation order is not, so fragmentation and the reserved-memory peak can differ from `3cf3d79`. The train check's warm step absorbs the first-step cost, but the training CLI's step 1 does not. | In `RadExperts.__init__`, call `lease` right after `register` when `budget_bytes is None`. That is eager staging, exactly as at the base commit, and parity stays safe because it loads one layer at a time. Then adjust `test_rad_experts_register_lazily` to use a budget. About 3 lines. Do it before the MI300X preflight. |
| S2 | should-fix (future) | With a budget, every bank ever leased keeps a pinned host copy until release. For the full model that would be 52 GB of locked host RAM on top of the mmap. LRU over a cyclic layer sweep that is larger than the budget misses on every visit: 313 stages and 227 GB in a 161-token local run. | Nothing is needed for the current runs. If a budget is ever used for real training, add a guard that refuses a budget when `registered_bytes` exceeds a host cap, and choose a budget that is at least the working set (or use MRU eviction for sweeps). |
| N1 | nit | Two stage calls per decode: `grouped_scratch` leases and then `decode_hits` leases again. The second is a no-op, apart from `move_to_end`. | Leave it, or drop the inner lease. |
| N2 | nit | The only behavioural OOM guard skips without `HY4_M350_RAD`, and a plain `pytest trainer/tests` reports it as a skip without saying why that matters. | Export the variable in the RUNBOOK's CPU-suite line, which `run-checks.sh` already does. |
| N3 | nit | `stage_seconds` is host time. With pinned copies and `non_blocking`, it understates the device copy time. | Rename it, or document it. The RUNBOOK already says "host time". |
