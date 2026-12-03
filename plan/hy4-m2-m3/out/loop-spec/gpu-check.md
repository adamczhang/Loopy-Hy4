# Gate S: the Hy4 loop under speculation (stock Radiance v2.4.1 + keptn r3.2, branch `hy4-loop/spec`), m350 TP2 HIP 0+2 and TP1 HIP 0

**Status:** not run. Fixed after the review (`../loop-spec-review/REVIEW.md`; changes in `FIXES.md`). Run only after the GPU lane go.

**Driver:** `scripts/spec-check.sh`, scored by `scripts/verdict-spec.py` into `gpu/verdict.txt`.
- The keptn-port Gate 1 driver with speculation on: the same m1-runner `lib.sh`, `probe.py`, `checks.py` (resume) and `mixed.py`, the card check, the temperature pauses (81°C pause, 75°C resume) and one start retry.
- `scripts/spec-probe.py` (new): per-prompt greedy token ids with top-5 logprobs, and teacher-forced refeed with the margin of every miss, on two prompt sets. Every request is 1 client with a cold prefix cache.
  - **short:** G0's 5 prompts (128 tok) + Code000's 3 GREEDY prompts (256 tok).
  - **long:** two ~6-7K-token prompts of repository C++ (`long_prompt(22000, 5701)` = probe.py's arrival5.7K, and `long_prompt(22000, 7)` = pf6's corpus walk, unstamped), 256 tok each. They pass the 512-token sliding window (ring wrap) and the 2048-key dense limit (sparse selection, pooled keys), so rejected verify rows hit those states.
- `scripts/spec-metrics.py` reads the acceptance counters from `/metrics` (whole case, the 1-client run, the long leg).
- **It takes the heavy lock itself** and writes the holder note only once it holds it. Under an outer `flock -x heavy.lock`, it sees the parent and does not lock again. It stops at once if any radiance server is already running (it never stops one it did not start).

## What runs

| Item | Value |
|---|---|
| Engine | `/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance`: stock v2.4.1, unmodified |
| Spec home | `keptn/.home-spec`: `keptn/.home` (Gate 1) with the `hy4-loop/spec` build's `hyv4flash.so`, made by `make-home-spec.sh` |
| Stock home | `keptn/.home-stock`: the pristine r3.2 `hyv4flash.so`, as in Gate 1 |
| YAMLs (all pin `num-speculative-tokens`) | `scripts/tp2-m350-spec.yaml` (5, kernels without `hy4loop`), `-spec-loop.yaml` (5, with `hy4loop`), `-ngram-loop.yaml` (`spec-ngram: 5` + 5), `tp1-m350-spec-loop.yaml` (5, TP1, 4 seqs × 16384). Spec off: keptn-port's `tp2-m350-nospec.yaml` and `-nospec-loop.yaml` (0). |
| Common settings | DFly2 depth 5 as in keptn's tuned `base.yaml`; draft window fixed (the default). Otherwise as Gate 1: ctx 32768, batch 2048, 8 seqs, KV bf16, pin 0.62, host pool 26000 MiB. |
| Environment | `RADIANCE_HY4_ENGRAM_EPS=f32`, ROCm core-10.2 (m1-runner `env.sh`). TP2 `HIP_VISIBLE_DEVICES=0,2`, TP1 `=0`; the driver stops unless torch reports `03 09` and `03`, and each case checks the server log's serving cards (`rank N` lines) are exactly those. |
| Drafter check per case | spec off (`*-off`): no drafter line. `t2-half-ngram`: `prompt lookup only (--spec-ngram 5)` and no DFly2 (it runs with `RADIANCE_HY4_DFLY=0`, which keptn's plugin needs for `--spec-ngram`). Every other case: `'dfly2' proposes 5`. |

## Cases (in order)

| # | Case | Home / YAML | Environment | Steps |
|---|---|---|---|---|
| 1 | `stock-spec` | stock / spec | none | parity, det, tput1, gshort, glong, rlong |
| 2 | `off-spec` | spec / spec | none | parity, tput1 |
| 3 | `t1-spec` | spec / spec | `PASSES=1` | parity |
| 4 | `t1-controls-spec` | spec / spec-loop | `PASSES=1 GRAPH=1` | parity, tput1, rshort, rlong |
| 5 | `t2-zero-spec` | spec / spec-loop | `PASSES=2 DAMP=0` | parity, tput1 |
| 6 | `stock-off` | stock / nospec | none | parity, gshort, glong |
| 7 | `stock-sabotage` | stock / spec | `DFLY_SABOTAGE=1` | gshort, glong, rlong |
| 8 | `t2-half-off` | spec / nospec-loop | `PASSES=2 DAMP=0.5` | parity, gshort, glong |
| 9 | `t2-half-spec` | spec / spec-loop | same | parity, det, tput1, resume, gshort, glong, rshort, rlong |
| 10 | `t2-half-sabotage` | spec / spec-loop | same + `DFLY_SABOTAGE=1` | parity, gshort, glong, rshort, rlong |
| 11 | `t2-half-ngram` | spec / ngram-loop | same + `RADIANCE_HY4_DFLY=0` | parity, tput1, gshort, rshort, rlong |
| 12 | `t3-half-off` | spec / nospec-loop | `PASSES=3 DAMP=0.5` | parity, gshort, glong |
| 13 | `t3-half-spec` | spec / spec-loop | same | parity, det, tput1, gshort, glong, rshort, rlong |
| 14 | `mixed-controls-spec` | spec / spec-loop | `PASSES=1 GRAPH=1 LOG_STEPS=1` | mixed |
| 15 | `mixed-t2-half-spec` | spec / spec-loop | `PASSES=2 DAMP=0.5 LOG_STEPS=1` | mixed |
| 16 | `tp1-t2-half-spec` | spec / tp1-spec-loop, **HIP 0** | `PASSES=2 DAMP=0.5` | tput1, rshort, rlong |

Steps: `parity` = probe.py c1+greedy and G0 traces (Gate 1's), `det` = G0 ×2, `tput1` = 1-client 128 tok, `resume` = checks.py, `gshort`/`glong` = spec-probe greedy, `rshort`/`rlong` = spec-probe refeed (short: k ∈ {1,16,64,120,200,250,L/2,L-1}; long: k ∈ {1,64,128,200,255,L/2,L-1}).

## Pass conditions

### (A) Identity with DFly2 at depth 5 (unchanged): bit-identical 4/4 greedy sha256 and 5/5 G0 traces
`stock-spec` = `off-spec` = `t1-spec` = `t1-controls-spec`; `t1-controls-spec` = `t2-zero-spec` and its loop line shows damping 0; no driver failure in cases 1-5.
`t2-zero-spec` does **not** test virtual-KV rollback: at λ=0 the repeat pass's output is discarded, so its caches never reach a token. (B) carries that evidence (review N6).

### (B) The loop under speculation, prompt by prompt (8 short + 2 long prompts)
- **Greedy, per prompt.** For each pair below, every prompt whose token ids differ must **first** differ at a near tie: the larger of the two runs' logprob gaps between the two disputed tokens (from the top-5) is ≤ the tie. A prompt that differs with a clear margin fails, whatever the other prompts do.
  | Loop pair | Calibrated on (same batch shapes) |
  |---|---|
  | `t2-half-off` → `t2-half-spec` | `stock-off` → `stock-spec` |
  | `t3-half-off` → `t3-half-spec` | `stock-off` → `stock-spec` |
  | `t2-half-spec` → `t2-half-sabotage` | `stock-spec` → `stock-sabotage` (both sides 6-row verifies throughout) |
  - **The tie** is the largest such gap among stock's own divergences in the calibration pair, floored at 0.05 and capped at 0.5 nats. Stock diverging with a clear margin prints a warning.
  - **Like shapes only:** every request is 1 client, sequential, cold cache. M4's 1-vs-8-client effect (118/158 prompts changed) does not enter.
  - `t2-half-off` → `t2-half-ngram` is printed, informational (prompt lookup verifies only when its timing record says it pays).
- **Refeed, short and long,** for `t2-half-spec`, `t3-half-spec`, `t2-half-sabotage`, `t2-half-ngram`: every miss is a near tie (the tie calibrated on `t1-controls-spec` and `stock-spec` misses, same floor and cap), and the miss count is within one of `t1-controls-spec`'s for that set.
- **Determinism ×2:** `stock-spec`, `t2-half-spec`, `t3-half-spec`.
- **Rejection storms:** `stock-sabotage` and `t2-half-sabotage`, acceptance < 0.1 over > 100 drafts (5 of 6 verify rows thrown away every step).
- **The long leg really speculated:** drafts > 0 during `glong` in `stock-spec`, `stock-sabotage`, `t2-half-spec`, `t3-half-spec`, `t2-half-sabotage`.
- **No driver failure** in cases 6-13 (start, cards, drafter line, loop line, steps).
- Informational: `t2-half-spec` resume, and Gate 1's recorded `stock` vs today's `stock-off` (same engine and plugin; a mismatch means the day's engine drifted).

### (C) Mixed batch (informational, as in Gate 1, whose `mixed.py` also failed its own null run)
`mixed-controls-spec`, `mixed-t2-half-spec`.

### (D) TP1 on HIP 0, the pilot's shape (review N3)
`tp1-t2-half-spec` refeed short and long under the (B) refeed rule, and no driver failure. **Whether m350 fits one 32 GiB card is untested on this machine:** at TP2 each card holds 3.5 GiB static weights, 21.8 GiB of experts and 3.8 GiB of KV; at TP1 the static weights roughly double and experts stream from the 26 GiB host pool and the page cache, with 4 seqs × 16384 of KV. If the start fails with memory lines in the log, the verdict says `NO-FIT` (then the TP1 evidence has to come from the MI300X itself, before the pilot's first training step). It runs last, so a failed start disturbs nothing.

The verdict's last line is `SPEC GATE: (A) PASS|FAIL  (B) PASS|FAIL  (D TP1) PASS|FAIL|NO-FIT|NOT-RUN`.

**Reported as well:** acceptance and 1-client tok/s (probe c1 at 256 tokens, `probe.py tput --clients 1` at 128 tokens) for `stock-spec`, `off-spec`, `t1-controls-spec`, `t2-zero-spec`, `t2-half-spec`, `t2-half-ngram`, `t3-half-spec`, `tp1-t2-half-spec`. Spec-off references 69.4 (T=1), 54.7 (T=2), 47.2 (T=3); keptn reported ~107 with DFly2; upper bounds if acceptance held: ~84 at T=2, ~73 at T=3 (DESIGN.md §3). VmHWM and VRAM per case.

## Time estimate

**16 server starts, about 45-60 minutes** (lock held throughout).
- Gate 1's TP2 cases took about 1 minute each: READY in 26-36 s, a 40-check refeed in about 20 s, a 5.4K-token prefill in about 1 s.
- Per case here: start ~0.5 min; parity ~0.5 min; `gshort` ~0.5 min; `glong` ~0.5 min; `rshort` ~0.5-1 min; `rlong` ~0.5-1 min (2 generations + about 14 cold ~6-7K prefills); tput1, det and resume under 0.5 min. T=3 cases are about 1.5× slower.
- TP2 cases: about 35-45 minutes. The TP1 case: 3-10 minutes, mostly the first start (the whole trunk on one card, experts from host memory).

## Run (after the GPU lane go; nothing else on HIP 0+2)

```bash
OUT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/loop-spec
findmnt /run/media/adam-zhang/LAB; findmnt /run/media/adam-zhang/SERVE
# Only if keptn/.worktrees/spec changed since FIXES.md: rebuild (CPU) under the lock, then the home.
flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock \
  ninja -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/.worktrees/spec/build-spec -j32 hyv4flash
bash $OUT/make-home-spec.sh                                   # keptn/.home-spec
bash $OUT/scripts/spec-check.sh 2>&1 | tee $OUT/gpu.log      # takes the lock itself; writes $OUT/gpu/<case>/, verdict.txt
```

- The script stops every server it starts (`stop_rad` on each case and on exit) and refuses to run beside a server it did not start.
- `make-home-spec.sh` must run after the latest build: FIXES.md changed `hyv4flash.cpp` (N1), so the `.so` sha256 changes.

## Risks to watch on the first start

- **DFly2 not served:** the case fails `dfly2-not-served`. Read `<case>/spec-line.txt`; the plugin prints why (for example `dfly_sel` missing from the kernels line, or `RADIANCE_HY4_DFLY=0` left in the environment).
- **`t2-half-ngram`:** if it still fails `start`, read its `server.try1.log`: either the `spec-ngram` YAML key is not accepted (then drop the case and say so; do not edit mid-run) or DFly2 was declared (the `RADIANCE_HY4_DFLY=0` did not reach the server).
- **VRAM at T=3:** speculation adds 5 rows a sequence and DFly2's working set to T=3's repeat KV. If `t3-half-spec` refuses to start, set `max-model-len: 16384` in a copy of the spec-loop YAML for that case only (and for `t3-half-off`, to keep the pair alike).
- **Logprob-bit drift between spec on and off:** expected and not a failure. Greedy flips at near ties, refeed, determinism and the storms are what is held.
- **A long-prompt failure** (`greedy-long` / `refeed-long` steps): `spec-probe.py` asserts both long prompts tokenize to over 4096 tokens (`RAD_SRC` corpus present).
