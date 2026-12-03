# hy4-loop/spec: speculation with the loop on (loop-spec, 2026-12-03)

**Where:**
- Branch `hy4-loop/spec` off `8452620`, in worktree `keptn/.worktrees/spec`. `.worktrees/` and `.home-spec/` are in `keptn/.git/info/exclude`.
- Uncommitted.
- Build dir `keptn/.worktrees/spec/build-spec`, plugin home `keptn/.home-spec` (`make-home-spec.sh`).
- The full diff, new file included, is `spec.diff`.

**Design:** `DESIGN.md`. In short, no stock Radiance edit and no new hook point. Rollback is the stock positional mechanism, because every virtual layer is bound to its real layer's KV groups.

## Hunk map (against `8452620`)

### `plugins/hyv4flash_exl3/hyv4flash.cpp` (4 hunks)

| Line | Function | Change |
|---|---|---|
| 1103-1111 | `declare` | Replaces the F-S1 refusal. The loop graph (`graph_on()`) now refuses only KV streaming (as before), **i8 KV (new)** and **`--draft-coupling` with speculation (new)**. `max_spec > 0` is served. |
| 1122-1130 | `declare` | `df.configure` runs in every mode (the stock line, restored). Under the loop, a DFly2 target (`dfly_target_kv_layers` / `_index_layer`) inside the core **declines** DFly2 (`Dfly::refuse` once, at the first such target, so prompt lookup), with the reason in the log. The loop is off when `contains()` is false, so stock behaviour is unchanged. |
| 1370 | `declare` | The `dfly` flag is the stock line again: the drafter is declared and served under the loop |
| 1799 | `probe` | `has_dfly` is the stock line again: `draft_depth` 5 / `draft_depth_fixed` 1 with the loop. `kv_stream_ok` and `shape_probe_ok` stay 0 under the loop. |

- **Unchanged:** `step()`. The verify rows, virtual KV, snapshots and the drafter's passes need no change. DFly2's snapshot and query code is keyed on real layer indexes outside the core.
- Two of the four hunks restore stock text, so they carry no marker. Both remaining code hunks carry `// hy4-loop`.

### Tests

| File | Change |
|---|---|
| `tests/loop_spec_test.cpp` (new) | See below |
| `tests/loop_graph_test.cpp` | `invalid_settings`: the loop graph now *serves* `max_spec 2` (this fixture has no DFly2, so prompt lookup). The probe still reports `draft_depth` 0 here. |
| `CMakeLists.txt` | `hy4_loop_spec_test` (port) and `hy4_loop_spec_stock` (the same file on `git archive exl3-2.4.1-r3.2` sources). `hy4_loop_spec_off_matches_stock` diffs their `--fingerprint` output. Labels `host;unit`. |

What `loop_spec_test.cpp` checks, at TP1, 2 and 4 on every rank:
- **Fixture:** keptn's DFly2 unit model. Four layers: sparse 1 and 3, Engram before 1 and 3, DFly2 over layer 3. Core 1-2.
- **Fingerprint:** loop off with DFly2 at depth 5. Graph hash plus traces of a decode, a 2×6-row verify, a mixed verify + 16-row prefill, and DFly2's context and query passes. Equal to pristine r3.2. `PASSES=1` equals loop off.
- **Drafter under the loop:**
  - Controls, T=2 λ=0, T=2 λ=0.5, T=3 reuse+every, and T=2 layer mode all serve DFly2 (block 6, depth 5). The probe offers depth 5, and `final_hidden` is PERSIST.
  - The draft passes issue the controls' ops, which are also the stock op sequence. Where no route or Engram state is declared ahead of the drafter, they are hash-equal.
  - They touch no virtual layer, and only layer 3.
  - The context pass issues nothing.
  - Selection snapshots are taken as often as with the controls.
- **Verify addressing (rollback by construction):** on every trunk step (decode, verify, mixed), each virtual layer's cache operations equal its real layer's, with everything except the layer id compared: slots, block tables, state slots, positions, accepted counts, buffers and weights.
- **Scratch:** the first use of every `loop.*` buffer in each step is a pure write.
- **T=2 λ=0 with DFly2** equals the controls graph plus the repeat state (trimmed hash).
- **Engram history (fix S3):** on every trunk step the Engram history (`RAD_KV_CONV`) issues, as op + layer, equal the controls' (non-empty), so the history advances once a step on the real layers under speculation and the loop.
- **Fallbacks:**
  - Core 2-3 holds the target, so DFly2 is declined ("loop core") and the verify still runs.
  - `RADIANCE_HY4_DFLY=0` gives prompt lookup with the loop.
- **Refusals:** KV streaming, i8 KV (with and without speculation) and coupled drafts, in both graph modes. Loop off still declares with i8 and with coupling.

### What the CPU tests prove, and what they do not

- **They prove addressing:** every virtual layer's cache operations (slots, block tables, state slots, positions, accepted counts) equal its real layer's on decode, verify and mixed steps; scratch is written before it is read; the Engram history advances as with the controls; DFly2 touches only its target layers; the loop-off program equals pristine r3.2 (fingerprint).
- **So rollback is correct by construction:** the stock positional rollback then covers the virtual layers exactly as it covers the real ones.
- **They do not execute rollback:** no test steps a verify, applies an acceptance count and steps again; the fakes do not model the block manager, the ring or the scorer. Earlier text called these "rollback tests"; they are addressing tests.
- **The executed rollback test is the GPU check (Gate S):** the rejection storms (stock and loop) and refeed on 8 short and 2 long (~6-7K-token) prompts, the long ones past the 512 window and the 2048 dense limit.

## Build and tests (CPU, under the heavy lock)

**Result: 8 of 8 pass** (`tests.txt`, `build.log`, `build2.log`). The build ran under the heavy lock at -j32, 10:35-10:37 AM CT. **Re-run after the review fixes** (N1 decline loop, S3 Engram check): 8 of 8 pass, fingerprint still identical to pristine r3.2 on all 7 rank lines (`build3.log`, 11:21 AM CT).
- `hy4_loop_spec_test`
- `hy4_loop_spec_off_matches_stock`: 7 rank lines identical to pristine r3.2
- `hy4_loop_graph_test`
- `hy4_loop_off_matches_stock`
- `hyv4flash_test` (keptn's own, DFly2 included)
- `hy4_loop_math`
- `hy4_loop_adapter_parse`
- `hy4_loop_lerp_host`

The first run failed only on the new test's fixture: 4 experts give 1 a rank at TP4, which the grouped GEMM refuses. The fixture now has 8 experts.

**The checks can fail** (`mutations.py`, the test compiled against broken copies of `hyv4flash.cpp` in scratch):

| Broken copy | Check that caught it |
|---|---|
| A virtual pass writes the real layer's cache | "virtual layer addressed as its real layer" (238) |
| The pass input is never saved | "loop scratch written before read" (91) |
| No decline for a target in the core | "a target in the core declines DFly2" (7) |
| The old DFly2-off rule | "controls serve DFly2" (7) |

**Plugin:** the post-fix build `build-spec/radiance_home/architectures/hyv4flash.so` is sha256 `e93a8e56fb63f02e…` (the pre-fix one was `913b450acfb70fa9…`); rerun `make-home-spec.sh` before Gate S. The Gate 1 port is `1c05052a…`. `libr4d_hy4flash.so`, `exl3i.so` and `hy4loop.so` are Gate 1's.

**Recipe:**

```bash
K=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn; W=$K/.worktrees/spec
PATH=/opt/rocm/core-10.2/bin:$PATH cmake -S $W -B $W/build-spec -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$K/.sdk -DRAD_PLUGIN_INSTALL_HOME=$K/.home-spec \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++ -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DHY4_LOOP_ADAPTERS=$K/../.worktrees/m1/.cache/adapters
flock -x <heavy.lock> ninja -C $W/build-spec -j32 hyv4flash hyv4flash_test hy4loop hy4_loop_lerp_test \
  hy4_loop_graph_test hy4_loop_graph_stock hy4_loop_spec_test hy4_loop_spec_stock
flock -x <heavy.lock> ctest --test-dir $W/build-spec -j8 -R 'hy4_loop|hyv4flash_test' -LE device
bash plan/hy4-m2-m3/out/loop-spec/make-home-spec.sh       # keptn/.home-spec
```

## Behaviour

- **Loop off:** bit-identical to pristine r3.2 with speculation (CPU fingerprint). The GPU check confirms it in (A).
- **Loop on:** chain speculation with DFly2 (greedy proposals) or prompt lookup. KV streaming, i8 KV and coupled drafts are refused.
- **Default change for loop-on servers (fix S1):** the probe now offers DFly2 at depth 5 under the loop, so a loop YAML that omits `num-speculative-tokens` (default `auto`) now **speculates** where the `8452620` port ran plain decode. Every loop YAML must pin it: `0` for spec off (keptn-port's `tp2-m350-nospec-loop.yaml` does), `5` for DFly2. `spec-check.sh` refuses to start if any of its YAMLs omits the key. In this plan today the only loop YAMLs are keptn-port's and `out/loop-spec/scripts/`; `out/m3-triton/desk-*/engine.yaml` omit the key but are loop-off. Any later loop-on data collection, M4 eval or `kld-record` YAML must pin it.
- **Prompt lookup alone (`spec-ngram`):** needs `RADIANCE_HY4_DFLY=0` in the environment, loop or not (keptn's plugin ignores stock's `draft_head_off`; without it the engine refuses to start).
- **Acceptance under the loop:** see DESIGN.md §3. The GPU check measures it per setup.
