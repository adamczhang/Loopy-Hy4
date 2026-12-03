# Fixes after the review (loop-spec-fix, 2026-12-03)

Review: `../loop-spec-review/REVIEW.md` ("fix first, in the GPU driver only; the plugin diff is sound").
Code: `keptn/.worktrees/spec` (branch `hy4-loop/spec` off `8452620`, uncommitted). No GPU run, no server, no commit.

| Item | Fix | Where |
|---|---|---|
| **B1** ngram case cannot start | `t2-half-ngram` runs with `RADIANCE_HY4_DFLY=0`. Every case now checks it runs the drafter it claims: spec off = no drafter line; ngram = `prompt lookup only (--spec-ngram 5)` and no DFly2; all others = `'dfly2' proposes 5`. The ngram YAML says why and pins `num-speculative-tokens: 5` (stock requires it to equal `spec-ngram` when given). | `scripts/spec-check.sh` (`run_case`, case list), `scripts/tp2-m350-ngram-loop.yaml` |
| **B2** no case past 512 / 2048 | New `scripts/spec-probe.py`: a **long** set of two ~6-7K-token prompts (probe.py's arrival5.7K and pf6 corpus walks, unstamped), 256 greedy tokens each, plus refeed at k ∈ {1, 64, 128, 200, 255, L/2, L-1} with cold prefills. Runs on `stock-spec`, `stock-off`, `stock-sabotage`, `t2-half-off`, `t2-half-spec`, `t2-half-sabotage`, `t3-half-off`, `t3-half-spec`, `t1-controls-spec` (refeed), `t2-half-ngram` (refeed) and TP1. The verdict checks the long leg really speculated (drafts > 0). | `scripts/spec-probe.py`, `spec-check.sh` steps `glong`, `rlong` |
| **S1** default flips to speculation | All loop YAMLs pin `num-speculative-tokens` (keptn-port's spec-off loop YAML already pins 0); `spec-check.sh` refuses to start if any of its YAMLs omits it. PORT.md "Behaviour" states the default change and which plan YAMLs omit the key (only loop-off ones today). | `spec-check.sh`, YAMLs, `PORT.md` |
| **S2** count bar | The verdict compares **per prompt** (8 short + 2 long, token ids with top-5 logprobs): a prompt that differs must first differ at a near tie, the larger of both runs' gaps between the two disputed tokens ≤ the tie. The tie is calibrated on stock's own divergences (floor 0.05, cap 0.5 nats): spec on/off pairs on `stock-off` → `stock-spec`; the rejection stress `t2-half-spec` → `t2-half-sabotage` on a new **`stock-sabotage`** case (`stock-spec` → `stock-sabotage`, both 6-row verifies). Refeed misses carry their margins and must be near ties too, within one miss of controls. Every probe is 1 client, sequential, cold cache (like shapes only). | `scripts/verdict-spec.py`, `spec-probe.py`, cases `stock-off`, `stock-sabotage` |
| **S3** tests overclaim; Engram count | PORT.md and DESIGN.md say plainly: the CPU tests are addressing tests (rollback by construction); the executed rollback test is the GPU storms + refeed. New CPU check in `loop_spec_test.cpp`: on every trunk step, the Engram history (`RAD_KV_CONV`) issues, as op + layer, equal the controls' and are non-empty, for all 4 loop cases at TP1/2/4. | `tests/loop_spec_test.cpp` (`conv_issues`), `PORT.md`, `DESIGN.md` |
| **S4** lock trusted to caller | `spec-check.sh` takes the heavy lock itself (`exec env HELD=1 flock -x …`), or notices an ancestor `flock … heavy.lock` (no deadlock), and only then writes the holder note. It stops if any radiance server is already running. | `spec-check.sh` header |
| **N1** decline loop | `refuse` once, at the first target in the core (`std::any_of` + `break`). `mutations.py` M3 anchor updated (all 4 anchors re-checked). | `hyv4flash.cpp:1122-1130`, `mutations.py` |
| **N2** depth 5 offered when declined | Noted in DESIGN §2 table. | `DESIGN.md` |
| **N3** TP1 | New last case `tp1-t2-half-spec` on HIP 0 (bus 03 checked; only one serving card in the log): T=2 λ=0.5 with DFly2, tput1, refeed short and long. YAML `tp1-m350-spec-loop.yaml` (4 seqs × 16384). **Fit is untested**: verdict line `(D TP1)` reports `NO-FIT` if the start fails with memory lines. | `spec-check.sh`, `scripts/tp1-m350-spec-loop.yaml`, `verdict-spec.py` |
| **N4** adapter buffers | Unchanged (applies when the trained adapter lands): name its per-step buffers `loop.*`, re-run Gate S with it loaded. | — |
| **N5** speed estimates | Labelled upper bounds. | `DESIGN.md` §3, `gpu-check.md` |
| **N6** λ=0 proves no rollback | Stated in gpu-check.md (A) and printed by the verdict. | `gpu-check.md`, `verdict-spec.py` |
| other | The card check now reads the server log's serving lines (`card 0000:BB:00.0  rank N`); the old `grep 0000:03:00.0` matched the "not serving" listing too. | `spec-check.sh` |

## Not changed
- The plugin's four hunks (reviewed sound) apart from N1's loop; `step()` untouched.
- (A) bit-identity rules; (C) mixed (informational).

## Verified on CPU
- `spec-probe.py` and `verdict-spec.py` against a mock server (scratch): a flip at a real near tie (0.01 nats on both sides) passes; a flip with a clear margin on either side fails; refeed misses carry both margins; missing cases and driver failures fail their gate.
- `bash -n spec-check.sh`; the card-line pattern counts 2 serving cards in Gate 1's TP2 `stock/server.log`.
- Build and CPU tests: see PORT.md "Build and tests" (`build3.log`).
