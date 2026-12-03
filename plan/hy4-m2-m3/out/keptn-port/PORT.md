# Hy4 loop on stock Radiance v2.4.1 + keptn's plugin r3.2 (keptn-porter, 2026-12-03)

**Where:** `keptn/` on branch `hy4-loop/port-r3.2`, uncommitted, on tag `exl3-2.4.1-r3.2` (`6e3f284`).
- Six files modified: +261 / -29.
- Ten new files.
- The full diff is in `port.diff`; it includes the new files.
- Every hunk in a modified file carries a `hy4-loop` marker (38 of 38), and every new file opens with one.

**Origins:**
- **A:** path A, `git diff b279a48 2178b49 -- plugin`, our loop on r3.1.
- **F:** the reviewed fork port, `de153052`, with its reviews REVIEW.md and RECHECK.md.
  - "F-B1" and similar labels name the review finding a change carries.

**Method:**
1. Path A applied to r3.2 with `patch -p2`: 15 of 18 `hyv4flash.cpp` hunks applied with offsets, and every other file applied.
2. The 3 rejects were rewritten by hand: the `declare()` read, the trunk loop, and the `step()` traversal.
3. Then the F fixes were carried over.
4. **No hook point needed restructuring.** r3.2 removed `_calib.h`, so the calibration refusal and the `after_engram` hook were dropped.
5. r3.2 has none of the fork-only F27, W2 or tail-meta paths, so those fork hunks have no counterpart.

## Hunk map

### `plugins/hyv4flash_exl3/hyv4flash_loop.h` (new)

- Config, validation and schedule; taken from F verbatim.
- `enabled()` is `passes > 1`, so λ=0 runs the repeats (F-B1).
- `graph`/`graph_on()` is the controls-only switch `RADIANCE_LOOP_GRAPH=1`, and it requires `PASSES=1` (F-B1).
- Every `RADIANCE_LOOP_*` value is validated whenever it is set: ERANGE, leading spaces, empty values, and core and Engram rules (F-S2).
- The liveness set is a `std::set`, so TP order is deterministic.
- Schedule, `LoopStep`, virtual KV ids (64 + 32·(p-1)) and `LoopLiveScope` are from A.

### `plugins/hyv4flash_exl3/hyv4flash.cpp`

| Line | Function | Change | Origin |
|---|---|---|---|
| 52-66 | includes | `rad_op_reads`/`rad_op_writes` redirected to the liveness trackers around the block headers | A, F marker |
| 194-200 | `Model` | `loop`, `traversal`, `repeats[pass-1][layer-start]`, `loop_prev`, `save_prev`, `loop_lerp` | A |
| 793 | `buffers` | no attention cut (`cut_on`) when `graph_on()` | A, F (`graph_on`) |
| 839-840 | `trunk_layer` | Engram `every`: `declare_loop_replay` on core Engrams | A |
| 858-860, 887-888 | `trunk_layer` | `junction_input`: no fused junction input across a loop boundary | A, F comment |
| 926 | `trunk_layer` | no last-layer pack when `graph_on()` | A, F |
| 959-960 | `trunk_layer` | `declare_loop_routes` after `ffn.declare`, when the route is `reuse` | A; F placement |
| 962-967 | `trunk_layer` | tail-0 `j_end` at Engram and loop boundaries | A |
| 1038-1078 | `declare_loop` (new) | repeat layers: copies with virtual attention, index and tail KV bindings; `route.replay`; `loop_prev`/`save_prev`/`loop_lerp` when λ≠1; the `/graph` note `Hy4 loop: layers …` | A; F signature (liveness moved to the caller) |
| 1103-1106 | `declare` | read and validate the loop right after `read_shape`; refuse speculation and resident KV when `graph_on()` | A, F-S1 |
| 1117-1119 | `declare` | skip `df.configure` (the DFly2 snapshots) when `graph_on()` | F |
| 1293-1300 | `declare` | no pipeline; `LoopLiveScope` per core layer; `rad_buf_concurrent` on core operands in both graph modes | A, F |
| 1308 | `declare` | no final fused `j_end` when the core ends at the last layer | A |
| 1359 | `declare` | no DFly2 drafter when `graph_on()` (speculation is refused anyway) | A, F |
| 1380-1381 | `declare` | `declare_loop` appended last, so controls T=1 and T=2 share handles | F |
| 1575-1592 | `step` | traversal loop; save the pass input; pass 0 runs the Engram, later passes run `loop_replay` (a no-op unless `every`) | A, F (null-guarded replay) |
| 1601-1602 | `step` | tail compaction keyed on the last traversal step (`m.tail_meta` is 0 on stock 2.4.1) | A |
| 1737-1739 | `step` | `loop_lerp` after a damped output | A |
| 1786-1806 | `probe` | full loop read (F-S2); when `graph_on()`: no DFly depth, `kv_stream_ok=0`, `shape_probe_ok=0` (the stager) | A, F |

### `plugins/hyv4flash_exl3/hyv4flash_engram.h`

| Line | Change | Origin |
|---|---|---|
| 120-123 | `loop_key`, `loop_value`, `loop_mask`, save ops, `replay_gate`, `gate_eps` | A |
| 340 | `gate_eps = eps` (the same `RADIANCE_HY4_ENGRAM_EPS` value as `op_gate`) | A |
| 372-396 | `declare_loop_replay`, and `loop_replay` with a null guard | A, F |
| 464-468 | pass 0 saves key, value and mask when `every` | A |

### `plugins/hyv4flash_exl3/hyv4flash_moe.h`

| Line | Change | Origin |
|---|---|---|
| 556-570 | `Ffn::declare_loop_routes`: persistent ids and weights, save and load casts | A |
| 600 | no `t_logits` tap on a replayed route | A |

### `common/exl3_arch/rad_block_moe_q_exl3.h`

| Line | Change | Origin |
|---|---|---|
| 462-467 | `MoeQEXL3::loop_route` (`replay` flag, buffers, casts) | A |
| 2333-2340 | `pass()`: on replay, load the saved ids and weights instead of router, top-k and scatter fusion | A |
| 2369, 2374 | skip `topk_scatter` and `topk` on replay; `op_scatter` still runs on the loaded ids | A |
| 2386-2391 | pass 0 saves ids and weights | A |

**F-S3 (`shared_up` on reuse) does not apply to r3.2.**
- `shared_up` and `side->at(0)` run after routing on every path, including replay.
- Hy4 declares no shared arm in MoeQEXL3 (`op_sgate == 0`). The shared expert runs as side ops, which replay does not skip.
- The test guards the general case (`loop_graph_test.cpp`, reuse cases).

### Build and tests

| File | Change | Origin |
|---|---|---|
| `CMakeLists.txt:135-137` | `plugins/hy4loop` under `EXL3_BUILD_HY4` + HIP, added before the arch plugin | A (`path-a/`), adapted to keptn's CMake |
| `plugins/hy4loop/{CMakeLists.txt, loop_lerp.cpp, .h, .hip}` (new) | separate kernel plugin `hy4loop.so` (op `loop_lerp`: device and host reference; `-ffp-contract=off`); libr4d_hy4flash stays the release's | A |
| `plugins/hyv4flash_exl3/CMakeLists.txt:36-99` | tests: `hy4_loop_graph_test`; `hy4_loop_off_matches_stock` (the same test built on `git archive exl3-2.4.1-r3.2` sources, with diffed fingerprints); `hy4_loop_math`; `hy4_loop_adapter_parse` (cache `HY4_LOOP_ADAPTERS`, skip 77 without fixtures; F-N3); `hy4_loop_lerp_host`; `hy4_loop_lerp_device` (label `device`) | A, F |
| `tests/loop_graph_test.cpp` (new) | see below | A + F checks |
| `tests/loop_schedule_cases.inc`, `test_loop_math.py`, `hy4_loop_adapter_parse.py` (new) | verbatim from F | F |
| `tests/loop_lerp_test.cpp` (new) | from A | A |

What `loop_graph_test.cpp` covers:
- A's golden schedules, virtual bindings and issue-order checks, over TP1/2/4.
- New in this port:
  - plain T=1 equals stock (graph and trace);
  - controls change the graph, bind no virtual KV and write no loop note;
  - T=2 λ=0 is the controls graph plus 2 ops, 1 buffer and virtual bindings (hash after trimming, F-B1);
  - one lerp per step, and every transient operand in the repeat window is concurrent;
  - 15 invalid settings refused at declare (and at the probe, apart from the anchor rule);
  - speculation and resident KV refused in both graph modes;
  - probe flags checked.
- The fixture now uses EXL3-V3 experts (r3.2 refuses A's IQR encodings).
- Graph hashes use bf16 experts, because the recording fakes keep a dangling weight `source` pointer for EXL3-V3 planes. That is a fixture artifact in stock code; traces cover both encodings.

Removed from path A: `UPSTREAM.md`, `path-a/CMakeLists.txt` and `tools/make_loop_home.sh`. keptn's own CMake replaces them, and so do `make-sdk.cmake` and `make-homes.sh` in this folder.

## Behaviour (claims, and where each is checked)

- **Loop off is the stock plugin, bit for bit.**
  - With no variable or `PASSES=1`, every new branch is guarded; no buffer, op or binding is added, and the probe is unchanged.
  - `hy4_loop_off_matches_stock` diffs the port against the pristine r3.2 source, TP1/2/4: graph hash (bf16) and traces (bf16 and EXL3-V3). They are identical.
  - Other plugins that include `rad_block_moe_q_exl3.h` gain one unused member and dead branches.
  - `hy4loop.so` registers only `loop_lerp`, which only a damped loop declares.
- **Controls T=1 vs T=2 λ=0:**
  - checked in the graph test (prefix-identical graph);
  - λ=0 restores the saved stream exactly: `loop_lerp` returns input bits at λ==0 (`hy4_loop_lerp_host`, `test_loop_math.py`);
  - the GPU bit-identity is Gate 1 (b).
- **Core layers are a config value:** `RADIANCE_LOOP_CORE` (default 11-20, inclusive), with `engram_rule` anchor by default; the anchor rule is enforced.
- **Loop buffers are on the GPU only.** `loop_prev`, the Engram replay and the route caches are `decl_b`, whose default domain is `RAD_DOMAIN_DEVICE`, with kind PERSIST. There are no host copies.
- **Serving:** run with `RADIANCE_HY4_ENGRAM_EPS=f32`. The replay gate uses the same eps as `op_gate`.
- **Inherited nits (F-N2), unchanged:** control vectors and taps on core layers fire on every pass.

## Build recipe (CPU only)

```bash
K=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn; OUT=$K/../plan/hy4-m2-m3/out/keptn-port
cmake -DRAD=/run/media/adam-zhang/LAB/Projects/Radiance -DPREFIX=$K/.sdk -P $OUT/make-sdk.cmake   # SDK prefix, no writes to Radiance
PATH=/opt/rocm/core-10.2/bin:$PATH cmake -S $K -B $K/build-hy4loop -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$K/.sdk -DRAD_PLUGIN_INSTALL_HOME=$K/.home \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/clang++ -DEXL3_OOT_GFX12_TARGETS=gfx1201 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DHY4_LOOP_ADAPTERS=$K/../.worktrees/m1/.cache/adapters
flock -x <heavy.lock> ninja -C $K/build-hy4loop -j32          # 220 steps, 3 min 44 s
flock -x <heavy.lock> ctest --test-dir $K/build-hy4loop -j16 -LE device
# the pristine hyv4flash.so for .home-stock (host-only build of the tag):
git -C $K archive exl3-2.4.1-r3.2 | tar -x -C $K/build-stock/src && cmake -S $K/build-stock/src -B $K/build-stock -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$K/.sdk -DEXL3_BUILD_HIP=OFF -DEXL3_BUILD_TESTS=OFF \
  -DEXL3_BUILD_{KERNELS,QUANT,QWEN35,GEMMA4,BAILING,NEMOTRONH,RICURSIVE}=OFF && ninja -C $K/build-stock
bash $OUT/make-homes.sh     # keptn/.home (port + hy4loop) and keptn/.home-stock (pristine hyv4flash.so)
```

- ROCm core-10.2 matches the stock v2.4.1 build and its SDK (`RAD_HIP_RUNTIME`); r3.2 pins no ROCm version.
- `.sdk/`, `.home/` and `.home-stock/` are in `keptn/.git/info/exclude`, and `build-*` is git-ignored upstream.
- `hyv4flash.so` sha256: port `1c05052a14294a81…`, pristine `82b4698177c0b52b…`.
