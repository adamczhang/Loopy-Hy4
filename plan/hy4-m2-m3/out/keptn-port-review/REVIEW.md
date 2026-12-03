# keptn-port-review: the Hy4 loop port onto keptn r3.2

2026-12-03, Opus. A read-only review of the uncommitted diff on `keptn/` branch `hy4-loop/port-r3.2` (base `exl3-2.4.1-r3.2`,
`6e3f284`): 6 modified files and 10 new ones.

**What was used:**
- The references: path A, the fork port `de153052`, and m1-port-review plus m1-port-recheck.
- keptn's r3.1→r3.2 diff.
- The stock Radiance v2.4.1 core source.

**What was run:** only the existing host tests (`ctest -LE device -R 'hy4|hyv4flash'`, 8/8 passed, under the heavy lock, drives at 40-42°C) and
`hy4_loop_graph_test` itself, to read its refusal messages. Nothing was rebuilt, and nothing ran on the GPU or a server. PORT.md's claims were
treated as claims to check. File paths are relative to `keptn/` unless stated.

## Verdict: **go for Gate 1**

- **No blockers.**
- **Loop off is stock.** It holds in the code, and the fingerprint test is able to catch a difference (Q1).
- **Semantics match path A,** and the fork's fixes are carried. The two "does not apply" claims (shared_up, calibration) are both true for r3.2.
- **The Gate 1 script compares the right pairs** on the right engine, cards and model.
- **Three should-fix items:**
  - two are cheap runbook guards for the GPU lane (S1, S2);
  - one (S3) must be done before anyone serves the loop with i8 KV. It is not a Gate 1 condition.

## Findings

### Blockers
None.

### S1 · should-fix (before the lane) · the card mapping is checked only after the server is up, and a mismatch does not stop the case
- **Where:**
  - `plan/hy4-m2-m3/out/keptn-port/scripts/gate1-keptn.sh:29` exports `HIP_VISIBLE_DEVICES=0,2` and never checks the mapping before the first start.
  - `:60` greps `server.log` for buses 03/09 only after `start_rad`, and on a mismatch it just appends to `failed` and runs the case's whole probe set anyway.
  - `gpu_idle` (`m1-runner/scripts/lib.sh:5-11`) also looks only at buses 03 and 09.
- **Failure scenario:** after a reboot or driver change, HIP enumeration differs and index 2 is another card (the gaming card).
  - The m350 load (tens of GB a card) and all 13 cases run there.
  - That breaks the standing rule (HIP 0+2 only, check the mapping before use), and the verdict still prints PASS/FAIL from that run.
- **Fix:**
  1. Before the first `run_case`, resolve HIP 0 and 2 to PCI buses and `exit 2` unless they are 03 and 09.
     For example, `rocm-smi --showbus` or `rocminfo`, under the same `HIP_VISIBLE_DEVICES`.
  2. In `run_case`, turn the post-start bus check into `stop_rad; return`.

### S2 · should-fix (before the lane, cheap) · Gate 1 (a) has no stock null run, so a failure cannot be attributed
- **Where:**
  - `gate1-keptn.sh:84` runs `stock` with `parity tput1` only.
  - `verdict-keptn.py:73-74` requires `off` and `t1` to match `stock` bit for bit.
- **Why it matters:** run-to-run bit identity of **stock 2.4.1 + r3.2 on m350 TP2** has never been shown. The recheck's evidence was u3 on
  Code000's fork. This YAML runs tiered experts (`expert-pin-top: 0.62`, `host-pool-mib: 26000`, `ngram-placement: ram`).
- **Failure scenario:** (a) fails 3/5 traces. Nobody can tell whether the port or stock nondeterminism caused it, and the lane is spent.
- **Fix:** give `stock` the steps `"parity det tput1"` and print `det("stock")` next to gate (a).
  - About 1-2 minutes.
  - Gate (a) is then interpretable either way.

### S3 · should-fix (before any i8-KV loop run; not a Gate 1 condition) · loop + X-07 i8 latent KV is neither tested nor refused
- **Where:** r3.2's new feature is `--kv-cache-dtype i8` (`hyv4flash.cpp:1107-1113`, `latent_group` at about `:738-760`). keptn's r3.2 examples now
  enable it (`17c6e0e`).
  - Every loop test declares with `kv_dtype = RAD_BF16` (`tests/loop_graph_test.cpp:232, 397`).
  - The fixture's `kv_lora_rank` is 32 (`:42`), which i8 refuses anyway.
  - Gate 1 uses bf16 KV (`scripts/tp2-m350-nospec.yaml:19`).
- **Risk:** low by construction. The virtual layers bind the same latent group (`hyv4flash.cpp:1054`), and the store and absorb ops are shared
  handles. But the virtual-layer bindings, issue order and lint are never checked on the i8 row form, which uses `hy4_kv_store` and the absorb fold.
- **Failure scenario:** someone copies keptn's i8 example YAML for the sweep or the pilot data run, and the loop runs on a path no test or gate
  has seen.
- **Fix:** either one of these:
  - add an i8 variant of `controls_vs_repeats` and one schedule case, with `kv_lora_rank 128` and an even `qk_rope` in a second fixture;
  - or refuse `s.kv_i8 && m.loop.graph_on()` in `declare` next to the speculation refusal, until it is tested.

### Nits
- **N1 · test gap · the EXL3-V3 graph is not hash-compared.**
  - `tests/loop_graph_test.cpp:62-66, 278, 298, 328`: graph hashes use bf16 experts. The EXL3-V3 runs compare traces, op/buffer counts and
    bindings, but not the buffer table (kind, domain, shape), the weights or the concurrent list.
  - The dangling pointer is a **test-fake artifact, not a stock bug**:
    - `common/tests/arch_fakes.h:207-209` stores `RadWeightDecl` by value, keeping the caller's `source` pointer, which `exl3_dense_op.h:237`
      points at a temporary name;
    - real Radiance copies it at declare (`Radiance/core/build/rad_builder.cpp:161`, `w.source = … scoped(d->source)`), so the server is not
      affected.
  - The gap is small today: the port changes nothing in MoeQEXL3's declare.
  - Fix: a test-local `graph_hash` variant that skips `w.d.source`, run on the EXL3-V3 graph too. Or make the fake copy `source`/`planes` into
    `RecWeight` strings (an upstream change in keptn's fakes, so take the test-local route).
- **N2 · inherited F-N2/R4 · control vectors and taps fire on every pass** (`hyv4flash.cpp:1725, 1736`).
  - Stock 2.4.1's `rad_block_hc.h` has no tgate PID, so the λ=0 bit-identity concern is gone. Steering is still applied T times at λ>0.
  - Fix: refuse `ctx->cvec` when `graph_on()`, or gate it to `iteration.pass == 0`.
- **N3 · inherited R6 · controls mode writes no note.**
  - Only `enabled()` notes (`hyv4flash.cpp:1072`). A lost `RADIANCE_LOOP_GRAPH=1` turns (b) into a false fail, never a false pass.
  - Fix: add a `Hy4 loop: controls only` note and grep it for `t1-controls`. Notes are not in the program, so the graphs stay equal.
- **N4 · the script relies on the caller for the heavy lock.**
  - `gate1-keptn.sh:5,18` writes `heavy.holder` but never checks that the lock is held. A bare `bash gate1-keptn.sh` would run beside another
    heavy job.
  - Fix: the script takes the lock itself (`exec 9>"$L/heavy.lock"; flock -x 9`), and the runbook (`gpu-check.md:60`) drops the outer `flock`.
- **N5 · the verdict's GATE line ignores `failed` entries** (`verdict-keptn.py:75, 118`).
  - `a3 = True` is dead code.
  - Entries such as `off:card-03-missing`, `t2-zero:server-died` or `t1-controls:unexpected-loopline` affect the GATE line only if they also
    break parity.
  - Fix: fail (a)/(b) when `failed` has any entry for `stock|off|t1|t1-controls|t2-zero`.
- **N6 · inherited N1 · the `rad_op_reads` macro redirect is per translation unit** (`hyv4flash.cpp:52-66`).
  - It is harmless here, because `hyv4flash.so` is one translation unit: `plugins/hyv4flash_exl3/CMakeLists.txt:3-7`, with
    `exl3_arch_common` an INTERFACE library at `CMakeLists.txt:88`.
  - The concurrency assertion in `controls_vs_repeats` (`loop_graph_test.cpp:308-322`) is the safety net if that changes.
- **N7 · labelling.** `.home-stock` differs from `.home` only in `hyv4flash.so`. Its `libr4d_hy4flash.so` and `exl3i.so` are the port build's
  (`make-homes.sh:27-31`), not released binaries. That is right for an arch-plugin A/B. Say "pristine arch plugin", not "stock release", in
  results.

## Answers to the brief's questions

### 1. Loop off = stock, bit for bit: **yes**

**Every loop-off difference is inert:**
- **Validation:** `m.loop.read` (`hyv4flash.cpp:1104`) returns `nullptr` with nothing set, and parses nothing into the graph.
- **Macro redirect:** with no `LoopLiveScope`, `loop_op_reads` forwards unchanged (`hyv4flash_loop.h:136-150`).
- **Graph guards:** every new graph branch is guarded by `graph_on()`, `contains()` or `enabled()`, all false at PASSES=1 without GRAPH. That
  covers `:793, 839, 859, 926, 959, 962-967, 1105, 1118, 1293-1300, 1308, 1359, 1381`.
- **The `j_end` rewrite** (`:962-967`) equals the old `for (e : engram_layers)` loop, because Engram ids are unique.
- **step():** with the loop off, `steps = m.layers.size()`, `LoopStep{at}` has pass 0, `save_prev` and `loop_lerp` are 0, and the tail
  condition `at + 1 == steps` is the old `i + 1 == size` (`:1576-1606, 1737`).
- **probe():** the expressions are equal when off (`:1786-1806`).
- **MoeQEXL3:** `reuse` is false, so `rfused`/`sfused` and the topk branches are unchanged, and `save_ids == 0`
  (`common/exl3_arch/rad_block_moe_q_exl3.h:2333-2391`).
- **Engram:** `save_key == 0`, and `gate_eps` is an unused store (`hyv4flash_engram.h:340, 464`).
- **Ffn:** `replay` is false on physical layers (`hyv4flash_moe.h:600`).

**Can the fingerprint test catch a difference? Yes, within its fixture:**
- **`graph_hash`** (`common/tests/arch_fakes.h:1335-1370`) covers:
  - every op with its params, weights, read/write sets and resolution;
  - every buffer (name, dtype, kind, domain, shape), every weight, every KV group and binding;
  - the drafter declarations and the concurrent list.
- **`issue_hash`** (`:1373+`) covers every issued op, its row count and lane, and each operand.
- **The stock build** compiles the same test against `git archive exl3-2.4.1-r3.2` sources, with the pristine `common/exl3_arch` first on the
  include path (`plugins/hyv4flash_exl3/CMakeLists.txt:46-75`), and `diff -u` compares the printouts.
- **It would catch** a loop-off hunk that adds a buffer, op, binding or concurrency mark, or changes issue order.

**Its limits:**
- It fingerprints `PASSES=1` with the other loop variables set. The no-variable port is tied to that by `plain_one_pass`
  (`loop_graph_test.cpp:268-283`), not compared to stock directly. Equality is transitive, so that is fine.
- bf16 KV, `max_spec = 0`, no drafter in the fixture, no taps or cvec, one sparse layer.
- Graph hashes cover bf16 experts only (N1).
- The guards on the speculation and DFly paths are equal by inspection only.

### 2. Semantics: **match path A**

- **T passes over core layers.** The core is the default 11-20 (inclusive in the environment, `end` exclusive internally,
  `hyv4flash_loop.h:24, 71-80`).
  - `loop_schedule` (`:107-118`) gives the golden schedules in block and layer mode (`loop_schedule_cases.inc`, checked by
    `check_schedule`).
- **λ=0 still runs the repeats.**
  - `enabled()` is `passes > 1` (`hyv4flash_loop.h:32`).
  - The lerp kernel returns the input bits by branch at λ==0 (`plugins/hy4loop/loop_lerp.hip:25`, host `loop_lerp.cpp:45`).
- **The controls switch equals T=2 λ=0 minus the repeat.** `GRAPH=1` requires `PASSES=1` (`:62`). `graph_on()` drives every control.
  `declare_loop` is appended last (`hyv4flash.cpp:1381`), so the handles match.
  - The test trims T=2's ops, bufs and virtual binds and requires the controls hash (`loop_graph_test.cpp:329-336`).
  - It also checks +2 ops, +1 buffer, no virtual binds and no note in controls (`:298-325`).
- **The Engram anchor is added once.**
  - Repeats of the entry Engram call `loop_replay`, a no-op without `every` (`hyv4flash.cpp:1584-1590`; `hyv4flash_engram.h:391-396`).
  - History advances only in pass 0 (the test counts 2 `engram_ids` a step, `loop_graph_test.cpp:202`).
  - Anchor placement is enforced (`hyv4flash_loop.h:91-95`). The fixture's `engram_layer_ids` are one above the layer
    (`hyv4flash.cpp:362-393`), so core 2-3 refuses correctly.
- **MoE re-entry.**
  - `fresh` re-runs router, top-k and scatter on each pass.
  - `reuse` loads the pass-0 ids and weights and still runs `op_scatter` (`rad_block_moe_q_exl3.h:2336-2382`); `op_scatter` is always declared
    (`:1118-1122`).
  - The pass-0 save is guarded by `!reuse` (`:2386`).
  - The copies get `replay = cfg.reuse_routes` after `declare_loop_routes` set the handles (`hyv4flash.cpp:959-960, 1061`).
- **KV per pass.**
  - Virtual ids are `64 + 32·(p-1) + (l-start)` (`hyv4flash_loop.h:39-41`), bound into the same groups (`hyv4flash.cpp:1052-1059`).
  - Attention and indexer address KV only through `kv_cache(kv|index|tail, layer)` at step time (`hyv4flash_attn.h:641-724`,
    `hyv4flash_indexer.h:412-480`), so a repeat writes its own storage at the same positions. Stock core has no upper layer-id cap
    (`rad_builder.cpp` `bind_layer_kv` checks only `< 0`).
  - The Engram history group is bound only at `hist_layer` (`hyv4flash_engram.h:172`), and the test asserts conv groups get no virtual bind.
- **Coda untouched.** The 20→21 junction is tail-0 (`:962-967`), and layer 21 runs its own input norm (`junction_input` false, `:859`). Layers
  21-41 are visited once.

### 3. Fixes carried from the fork port

| Fix | Present and correct? | Evidence |
|---|---|---|
| F-B1: λ=0 runs repeats, and `GRAPH=1` controls | yes | `hyv4flash_loop.h:27, 32-34, 58-62` (identical to F) |
| F-S1: refuse speculation and resident KV | yes | `hyv4flash.cpp:1105-1106`; probe `kv_stream_ok`, `draft_depth`, `shape_probe_ok` at `:1786-1806`; test at `loop_graph_test.cpp:358-366` |
| F-S2: validation | yes | `hyv4flash_loop.h:54-97`; 15 invalid cases (`loop_graph_test.cpp:339-357`) |
| F-S4: markers | yes | 38 of 38 `-U0` hunks carry `hy4-loop` (recounted) |
| Recheck R1, R2, R3, R5 | yes, in the runbook | no `-e`, and `fail()` collects failures (`gate1-keptn.sh:6, 21`); mixed runs last with a controls null (`:99-100`); `resume` and `refeed` run on controls and `t2-half` (`:89, 92`); the temperature pause is in `lib.sh:25-26` |
| N3: adapter parse in CTest | yes | `plugins/hyv4flash_exl3/CMakeLists.txt:81-85` |
| R4, R6, N1 | not done (nits N2, N3, N6) | |
| Fork-only hunks (fused Engram F27, `may_compact`, W2 `loop_repeat`, tail meta) | correctly absent | r3.2 has no `op_gate_ihc_attn` or `entered_layer`, no W2 or offload window in MoeQEXL3, and `m.tail_meta = 0` (`hyv4flash.cpp:1379`) |

**"shared_up does not apply": verified.**
- In r3.2's `pass()`, `shared_up(...)` and `side->at(0)` run on every path after routing: `sh_first` at `rad_block_moe_q_exl3.h:2416-2419`, and
  otherwise `:2453-2456`. That includes replay, because neither call is under a routing branch.
- On replay `rfused`/`sfused` are false, so `shared_up` computes its own gate.
- Hy4 sets `c.n_ff_shared = 0` (`hyv4flash_moe.h:305`), so `op_sgate == 0` (`:2304`). Its shared expert rides `side`.

**"Calibration does not apply": verified.**
- r3.2 deleted `hyv4flash_calib.h` and every `m.calib.*` hook.
- The only remaining calibration path is MoeQEXL3's `Config::calib` (`rad_block_moe_q_exl3.h:329`, default 0). Nothing in hyv4flash sets it:
  `Ffn::probe` at `hyv4flash_moe.h:299-341` never assigns it.

**Path A vs port.**
- The MoE, Engram and Ffn hunks are A's, word for word apart from markers and the replay null-guard.
- The port's liveness scope is `contains(l)` only (as in F), while A had `contains(l) || contains(l-1)`.
- That is still correct: a boundary layer (21) declares no junction for 20, which is tail-0 in 20's own scope (`:859, 962-967`). The
  concurrency assertion covers it on TP1/2/4.

### 4. Refusals and validation: **complete**

- **Speculation and resident KV** are refused in both graph modes (`hyv4flash.cpp:1105-1106`), and the probe disables DFly and KV streaming.
- **Every variable is parsed whenever it is set:**
  - PASSES, GRAPH, MODE, ROUTE and ENGRAM always;
  - CORE's bounds when the graph is on or CORE is set;
  - empty, leading-space and trailing-junk values are refused, and so are ERANGE in `from_chars` and in `strtof` (DAMP), NaN, and values
    outside [0,1];
  - the anchor rule whenever any of GRAPH, PASSES>1, CORE or ENGRAM is set.
- **The probe** repeats the same checks minus the anchor rule (it has no Engram list).
- **Observed in the test run:** all 10 refusal messages fire, including the 8 anchor refusals.

### 5. Test fixture claims

- **r3.2 refuses IQR experts: true.** `hyv4flash_moe.h:335-339` accepts only `expert_bf16` or `expert_exl3i`. So the fixture's EXL3-V3
  recipe (80, mad, keptn's) is the right stand-in for m350.
- **The dangling pointer: test-only** (see N1). The fake keeps `RadWeightDecl::source` raw, and real Radiance copies it.
- **The bf16 graph-hash gap:** the EXL3-V3 paths are covered by:
  - issue traces (stock vs port at TP1/2/4, `exl3i trace=` lines);
  - schedules, bindings and issue order on all loop cases (`run(..., exl3i=true)` by default);
  - `controls_vs_repeats(..., true)` (counts, binds, concurrency, one lerp).

  Not covered: the EXL3-V3 buffer table and concurrent list, by hash (N1). TP2/TP4 width-sharded EXL3-V3 experts are exercised: the fixture has
  `n_ff_exp` 512, and 512 % (128·world) == 0.

### 6. TP: **sound**

- **Every rank builds the same traversal:** it comes from the environment and declare is per rank, with `thread_local` scopes
  (`hyv4flash_loop.h:122`).
- **The liveness set is ordered** (`std::set`).
- **Each repeat issues the same junction all-reduces on every rank.**
  - Experts are width-sharded with `no_reduce` (`hyv4flash_moe.h:321`), so the reduction is in the junction.
  - The tail-0 boundary `j_end` carries `op_ar` (`hyv4flash.cpp:962-967`).
- **The loop buffers are replicated at full width:**
  - `loop_prev` is T×(hc·E);
  - the route ids and weights are model-wide top-k;
  - the Engram key, value and mask copies follow `eg.key`'s full `hc·n_embd` shape (`hyv4flash_engram.h:94-95`).
- **All loop buffers are on the device.** They come from `decl_b`, whose default domain is `RAD_DOMAIN_DEVICE`
  (`.sdk/include/radiance/arch/rad_arch.h:478-480`), and are PERSIST.
- **Lint and binding checks run per rank for TP1/2/4.**

**Stock core under repeats:**
- The **prefill stager** arms only with arena levels (`Radiance/core/engine_bringup.cpp:5699`), and those need `shape_probe_ok`
  (`:1945-1949`), which the port clears when the graph is on.
- The **file stager** handles a backward jump by finishing its buffers and re-reading the layer (`core/place/stager.cpp:601-616`). That costs
  speed, not correctness.

### 7. Gate 1 script

| Check | Result | Evidence |
|---|---|---|
| Stock binary | yes | `gate1-keptn.sh:14` |
| `.home` vs `.home-stock` | yes | `:15, 84-87`; they differ only in `hyv4flash.so` (sha `1c05052a…` vs `82b46981…`, rechecked) and in `hy4loop.so` |
| m350 path | yes | both YAMLs `:12` |
| Same compiler for both plugin builds | yes | `/usr/bin/c++ -O3 -DNDEBUG`; no HIP conditionals in the plugin |
| TP2 on HIP 0+2, never HIP 4 | yes | `:29`, plus the post-start bus grep `:60` (see S1) |
| `exl3i` kernels | yes | YAML `:9` |
| `RADIANCE_HY4_ENGRAM_EPS=f32` | yes | `:57` |
| No speculation | yes | YAML `:15`; loop variables cleared at `:30-32` and in `start_rad`'s `env -u` |
| Check (a) | right pairs | `stock` vs `off` (no variable) and vs `t1` (PASSES=1), same base YAML (`verdict-keptn.py:73-74`) |
| Check (b) | right pairs | `t1-controls` vs `t2-zero`, same loop YAML (`:77`), plus the exact loop line (`:79`; `gate1-keptn.sh:63`) |
| Stops every server it starts | yes | `stop_rad` per case and an EXIT trap (`:19, 80`); I confirmed that bash runs the EXIT trap on SIGTERM |
| Heavy lock held | by the caller only | runbook `gpu-check.md:60` (N4) |
| Nothing writes into `Radiance/` | yes | |

**Why nothing writes into `Radiance/`:**
- The homes only symlink into it (`make-homes.sh:20-25`).
- The SDK is copied out with `file(INSTALL)` (`make-sdk.cmake`).
- The server reads `RADIANCE_HOME`; only `rad-tune` writes `tune/` (`core/plugin/registry.h:249`).
- `env.sh` sets ROCm core-10.2 paths only. Its u3 `MODEL` and `BIN` are overridden at `:14, 29`.

## Report

```
STATUS: done — review complete; 0 blockers, 3 should-fix, 7 nits; verdict: go for Gate 1
RESULT: Loop off = stock holds in code (all hunks guarded; MoE/Engram/Ffn inert) and the stock fingerprint diff can catch graph/issue changes (bf16 graph only).
        Semantics match path A; F-B1/S1/S2/S4 carried; shared_up and calibration "not applicable" both verified in r3.2; EXL3-V3 dangling pointer is fake-only (core copies source).
        TP and KV per pass sound; loop buffers device-only; stock stagers safe under repeats. ctest hy4|hyv4flash 8/8 pass (host, heavy lock).
        Should-fix: S1 check HIP 0/2 → buses 03/09 before the first start and stop the case on mismatch; S2 add det to the stock case; S3 loop+i8 KV untested (test or refuse before any i8 run).
FILES: plan/hy4-m2-m3/out/keptn-port-review/REVIEW.md
DIFF: n/a (read-only review)
ASK: PM — apply S1+S2 to gate1-keptn.sh (minutes), then give the GPU lane; S3 before any i8-KV loop work.
```
