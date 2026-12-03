# Review: path A untrained loop on keptn `hyv4flash` r3.1 (`c138d40`)

Reviewer `review-plugin`, 2026-12-02. This was a desk review only: no build, no GPU, no edits to the worktree.
Scope: `git diff b279a48 c138d40` (14 files, +967/-25), compared with stock Radiance 2.4.1 (`LAB/Projects/Radiance`
source, abi, `build/rad_include`, `core/runtime`) and Q (`radiance-looped-qfn`, read-only).
Line numbers refer to `c138d40` (the extracted copy is in `src/`, and the pristine `b279a48` is in `stock/`).

**Verdict.** The path is sound for the default configuration (core 11-20, block mode, anchor Engram rule, TP1/2/4).
Nothing found blocks the build lane or the A-gate. I found no high-severity defect.
- One **medium** correctness defect is latent: it gives silently wrong output when a core starts at a non-Engram
  layer and the trunk `attn_q_a` has an int8, w8h or wnh encoding. It does not trigger on u3 or u4, whose recipes
  store `attn_q_a` as u5 trellis. It does affect the 14-21 and 14-25 sweep cores on any other container.
- Two **medium** items are test-coverage gaps.
- There are five **low** items and four info notes.

Re-run checks (from `scripts/checks.sh`, the commands in `out/plugin/checks.log` re-pointed at `src/` and `stock/`):
**7 of 7 PASS** (six syntax invocations plus `bash -n`) and **Python 8 of 8 OK**, in 3.8 s. A preprocessor pass
(`g++ -E`) confirmed that the `rad_op_reads`/`rad_op_writes` redirect reaches every helper header (32 redirected
call sites, no direct call after the `#undef`).

---

## Findings, ranked

### M1 (medium, correctness, latent): a core entered at a non-Engram layer reads another layer's int8 input codes on passes ≥ 1
- **Where:** `plugins/hyv4flash_exl3/hyv4flash.cpp:851-863` (G-3b fused junction codes) and `:878`
  (`attn.declare(..., m.layers[l-1].j_end.codes_if())`). The step side is `hyv4flash.cpp:1581-1584`
  (`!entered`, so `hc_attn.pre` and `op_attn_norm` run on the repeated pass).
- **What:** if `l == loop.start` and layer `start` has no Engram, trunk_layer(start) declares the full junction of
  layer `start-1` with `jp` = the shared `junc_attn_in` int8/scale pair (`Codes::get`, one trunk-wide buffer).
  Layer `start`'s `q_a`/`kv_a`/`gate` are then declared **fed**, with no quantiser of their own
  (`hyv4flash_common.h:489-493`). On pass p ≥ 1 the previous step is the tail-0 junction of layer `end-1`, so
  `entered=false`. The loop recomputes `tr.x`/`tr.xn` in bf16, but nothing rewrites the fed codes. The three input
  linears read whatever `junc_attn_in` last held: the input codes of the last fused-junction layer before the
  boundary (layer `end-1` in block mode) from the previous pass. The output is silently wrong. Lint passes, because
  the buffer was written earlier in the step.
- **When it triggers:**
  - The fusion is on by default (`RADIANCE_HY4_FUSE_JUNCTION_Q`, `fuse_on` defaults on).
  - E % 128 == 0 holds for Hy4.
  - `code_form(attn_q_a)` must be `i8 && rot && g8 == RAD_FP8_BLOCK`. u3 and u4 store `attn_q_a`/`attn_gate` as
    `codes=u5 tcq=16` trellis (the `.recipe` files), so `linear_is_w8h`/`linear_is_wnh`/`linear_is_w8` are false
    and `jp` stays null. **The bug does not fire on u3.** It fires on any container with int8-row or affine
    wnh/w8h trunk attention weights.
  - It needs core starts 14 (the 14-21 and 14-25 sweep cores) or any start that is not 1, 11, 21 or 31, in both
    block and layer mode (layer mode has the same problem at `start` only).
- **Fix:** treat the core entry like an Engram boundary. In trunk_layer, change the condition to
  `l > 0 && lay.engram < 0 && !m.loop.boundary_after(l - 1) && !(m.loop.enabled() && l == m.loop.start)`, and in
  trunk_layer(start-1) declare `j_end` tail-0 when `m.loop.enabled() && l + 1 == m.loop.start`. A
  `boundary_before(l)` helper could cover both. `attn.declare` then gets `codes_if() == nullptr` and declares its
  own quantiser. Pass 0 changes only at the entry split, which is R10's expected cost. A cheaper alternative is to
  pass `jp = nullptr` for `l == start`, which keeps the fused junction but drops the fed codes.
- **Test:** add a graph-test case with a core that starts behind an Engram (see M2), with a fixture `attn_q_a`
  encoding that yields `CodeForm{i8, rot, FP8_BLOCK}`. Assert that every op reading `junc_attn_in` in pass p is
  preceded, in the same pass, by a write of that buffer.

### M2 (medium, test coverage): the graph test exercises only an Engram-anchored core with λ=0.5
- **Where:** `tests/loop_graph_test.cpp:112` (`RADIANCE_LOOP_CORE=1-2`, Engram id "2" maps to layer 1 = start) and
  `:111-117`.
- **What:** the test does not cover:
  - a core whose start is not an Engram layer (M1);
  - `pass0` with an Engram inside the core;
  - λ ∈ {0, 1} (the `loop_prev`/`loop_lerp` declarations are skipped at λ=1);
  - a core that includes the last layer (the head-junction skip at `hyv4flash.cpp:1305`);
  - `route=reuse` in block mode;
  - the anchor-rule refusal.
  `check_bindings` is good: it counts VL KV issues per group against the real layer. But no case checks issue order
  per pass, for example that pass p's attention for layer i uses VL(p,i) after pass p-1's layer `end-1`.
- **Failure scenario:** M1-type defects and boundary-junction regressions pass the desk and build lanes and surface
  only on GPU.
- **Fix:** add these runs: `{core 2-3 in a 5-layer fixture with Engram at 1, block, pass0}`,
  `{core 1-3 including the last layer, block, λ=1}`, `{block, reuse}`, and `{anchor with an interior Engram →
  declare refuses}`. Also add an ordered check that the sequence of `(layer id)` operands on `attn` ops equals
  `loop_schedule()` mapped through `virtual_layer`.

### M3 (medium, test design): the Python golden tests model the schedule independently and do not check the C++
- **Where:** `tests/test_loop_math.py:34-67` compared with `hyv4flash_loop.h:95-106` and
  `hyv4flash.cpp:1561-1731`.
- **What:**
  - The Python file reimplements block/layer order, damping placement and Engram rules on a scalar toy. It agrees
    with the C++ on every point I checked:
    - `save_prev` happens before the Engram, so an `every` Engram re-add sits inside the damped region in both.
    - Pass 0 is undamped.
    - Layer mode damps every repeat.
    - Engram history advances once.
  - The C++ lerp test vectors are hand-written, not generated from Python. I checked them by hand; they are correct,
    including RNE ties and `-0 → +0`.
  - Nothing ties the two together: no test runs `loop_schedule()` against the Python order.
  - Route reuse has no reference model at all.
  - `test_zero_damping…` uses an Engram at the core start, so `pass0` there is identical to `anchor`.
- **Fix:**
  - Emit the Python schedule as JSON (`[(layer, pass, save, damp)]` for 3-4 configurations) and have the graph test
    compare `loop_schedule()` with it.
  - Add a Python case with an interior Engram where `pass0`, `every` and `anchor` (refused) differ.
  - Add a route-reuse reference: pass p uses the ids and weights of pass 0.

### L1 (low, resource): `loop.anchor` is allocated and copied on every step but never read in path A
- **Where:** `hyv4flash.cpp:1053-1056` (declare) and `:1578-1579` (issue).
- **What:** it costs a PERSIST [max_tok, 12288] bf16 buffer of about 192 MiB per rank at max_tok 8192, plus one
  wide copy per step. It is meant for path B's entry.
- **Fix:** declare and issue it only when an adapter is loaded (path B), or leave it in and account for it in the
  fit report.

### L2 (low, fragility): the Engram replay mask is declared `{T,1}`, while the stock `eg.mask` is rank-1 `{T}`
- **Where:** `hyv4flash_engram.h:441` and `:445`. The stock mask is at `:101`; the `engram_gate` mask operand is
  `opd_idx(M,…)` in `libr4d_hy4flash/r4d_shapes.cpp:623`.
- **What:** the replay gate reads a rank-2 view where the original gate reads rank-1, and `decl_copy(T, 1, I32)`
  copies rank-1 into rank-2. Byte layout is identical, so this is likely harmless. But a shape check in `cast` or in
  `engram_gate`'s resolver could refuse it, and it would surface only with `ENGRAM=every`.
- **Fix:** declare `loop_mask` as `{T}` to mirror `eg.mask`. The layer/every graph-test lint covers it once that
  test is built.

### L3 (low, speed): routing histograms report only the last pass for core layers
- **Where:** `rad_block_moe_q_exl3.h:2609` and `:2632` (`route_report` once per `pass()`). In the core,
  `ctx.cpp:672-700` (`route_[layer]` is overwritten) and `:831` (the file stager reads the current counts).
- **What:**
  - The heat engine sees the counts of pass T-1 only, so with `route=fresh` experts used in earlier passes look
    colder. At TP2 with tiered experts in host RAM, this can raise per-step host-to-card traffic beyond R6's
    estimate.
  - Correctness is fine: the stager reads the counts buffer stream-ordered at each pass's first expert op, and the
    replayed `op_scatter` rewrites `ecnt` in reuse mode as well.
- **Fix:** none needed for path A. Measure it in the A-gate (tok/s for fresh against reuse). Option: accumulate
  counts across passes into a side buffer.

### L4 (low, robustness): `loop_lerp` fails at run time for M > 65535
- **Where:** `kernels/hy4loop/loop_lerp.hip:34` (gridDim.y = rows).
- **What:** if `max_tok` is configured above 65535, the step fails with `RAD_E_SHAPE` rather than being refused at
  load.
- **Fix:** refuse in `declare_loop` when `T > 65535`, or use a grid-stride over rows.

### L5 (low, memory): every transient touched by core-layer ops becomes whole-program live
- **Where:** `hyv4flash.cpp:1051` (`rad_buf_concurrent` on the tracked set).
- **What:** I believe the approach is correct. Every buffer a repeated op touches is unshared. A buffer touched only
  outside the core either spans the whole core or is dead during the repeats. Ops issued at several layers in stock
  already have whole-program buffers. But the arena growth is not quantified: per-layer attention and MoE scratch at
  max_tok 8192 for ten layers is unknown.
- **Fix:** read the planner's fit report and `--debug-graph` buffer counts at the first T=2 load. That is already
  part of R5; just record the delta from T=1.

### Info notes (no action needed for path A)
- **I1:** `ENGRAM=every` with core 11-20 also re-applies the *entry* Engram (layer 11) on every pass, so `every` is
  not `anchor` plus interior re-adds. That matches NOTES and the Python model, but say so in the sweep log.
- **I2:** damping is applied after `HcProject` (`l.proj.step`, `hyv4flash.cpp:1726-1731`). With control vectors
  on, the cvec contribution of a repeated pass is damped too. Control vectors are off in the plan.
- **I3:** the pipelined-tail branch `continue`s before the lerp (`:1714`). It is unreachable under the loop because
  `m.pipe_on` is forced off at `:1287`, but any future re-enable of pipelining at T ≥ 2 must move the lerp.
- **I4:** next-layer expert prefetch is never wired in hyv4flash (`xp_next` is never set), so re-issued layers
  cannot confuse `rad_expert_prefetch`.

---

## Checklist answers

1. **Virtual layers and per-pass state:** OK.
   - `VL = 64 + (p-1)·32 + (l-start)`. The read step refuses models with more than 64 layers and cores longer than
     32 layers. The maximum id is 287 at T=8, and `bind_layer_kv` has no upper bound (`core/build/rad_builder.cpp:357`).
   - Per pass, sparse layers bind the latent, `kv_index_keys` and `kv_index_tail` groups, and sliding layers bind
     their ring. The Engram CONV history is not rebound, and `hist_layer` is unchanged.
   - Every `kv_cache(...)` in Attn and Indexer reads the per-copy `layer` at issue time.
   - Positions and rope are unchanged per pass, which is correct.
   - Pass p reads pass p-1's `tr.h`: the boundary junction is tail-0, `entered=false`, and `hc_attn.pre` and the
     norm run on the current stream. The exception is M1's fed codes.
   - **T=1** issues exactly the stock op sequence: no extra ops, the `rad_op_*` wrappers are no-ops with a null
     scope, and `pack_h`/pipeline/drafter/`kv_stream_ok` are unchanged. The new code only adds a refusal for an
     invalid `RADIANCE_LOOP_PASSES`.
2. **Engram anchor and MoE routing:**
   - The anchor rule adds the Engram at `start` only on pass 0. The read step refuses anchor with any other Engram
     in the core. Engram ids are 1-based in config (`hyv4flash.cpp:399`, `ids[i]-1`), so layer 11 is correct.
   - Route reuse:
     - It bypasses every router path: the fused sigmoid scatter, the fused GEMM-topk-scatter, topk-scatter, glm
       sigmoid, and topk.
     - It still runs `op_scatter`, which is always declared (`rad_block_moe_q_exl3.h:1113-1119`).
     - It recomputes the shared gate, because `gate_done` is false when the fused ops are skipped.
     - The copy dtypes (I32 ids, F32 weights) match `w.moe.ids`/`ew` (`hyv4flash_moe.h:248-249`).
     - Saves happen only on the original layer object; the copies carry `replay=true`.
3. **Damping:**
   - The lerp is `x + λ·(y−x)` in F32 with one bf16 RNE rounding. It is bit-equal across the HIP kernel, the host
     reference and Python. λ goes float→double→float exactly, `-ffp-contract=off` is set on `hy4loop`, and λ ∈ {0,1}
     copies bits.
   - It applies at block exit (block mode) or after each repeat (layer mode). Pass 0 is never damped.
   - Env parsing is strict (`from_chars`, full match; `strtof` with a full-consume check, finite, in [0,1]).
     Defaults: passes 1, core 11-20, λ 1, block, fresh, anchor. Other knobs are ignored at T=1.
4. **Reuse from Q:**
   - Only the bf16 helpers, the kernel launch and registration pattern, the VL scheme and the home script were
     reused. They are width-agnostic: n = hc·n_embd = 12288 comes from the model, and the registration exports
     match Q's `loopk.cpp:171-190`.
   - No QFN-specific assumptions were found.
5. **Build risks:**
   - **Link and loading:** hyv4flash upstream is header-only plus the SDK (`plugins/hyv4flash_exl3/CMakeLists.txt`
     links only `exl3_arch_common`), so path-a's single-source target matches. All lerp helpers are `static inline`
     in `rad_plugin.h`, so `hy4loop.so` dlopens standalone.
   - **Schema and kernel list:** the `loop_lerp` op is new; confirm no clash with `rad-schemas`. `hy4loop` must be in
     `server.kernels`, which the HY4_NEED message tells the user.
   - **Graph capture:** the runtime's `haz_mark` (`core/runtime/ctx.cpp:1241`) orders by recorded byte ranges, so
     re-issued ops are safe on the tape.
   - **TP:** the stream is replicated per rank, all ranks issue collectives in the same schedule, and the router
     ids are model-wide.
   - **Residual flag risk:** path-a compiles the host plugin with the source tree's `RadAddPlugin.cmake` flags
     rather than keptn's installed-SDK build. Host code does little arithmetic, but the T=1 parity gate is what
     settles it.
6. **Python goldens and the C++:** the math matches (see M3), but the Python tests do not exercise the C++
   schedule or the routing code.

## Suggested addition to the GPU A-gate (cheap, strong)
Run **T=2, block, core 11-20, λ=0, route=fresh** against **T=1 with `RADIANCE_HY4_PIPE=0` (serial prefill, as T≥2 forces)**. Expect
bit-identical greedy tokens and logprobs.
- Why it should hold: with core 11-20, pass 0's graph equals stock (both boundaries are already tail-0 junctions
  because of the Engrams at 11 and 21), λ=0 restores `tr.h` bits, and the coda's caches see identical inputs.
- What a mismatch would show: a repeated pass clobbering shared state read later (scratch aliasing, the indexer
  `sel`, MoE wires, Engram windows), which no desk test can rule out.
- Cost: one extra load, about 10 min.
