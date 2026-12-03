# Brief: gates-v2 (Opus) — Gate S follow-up cases + the revised verdict rule

Read `brief-common.md`, then `out/gates-diag/DIAG.md` (the diagnosis), `out/loop-spec/gpu-check.md` and
`out/tp4-gates/gpu-check.md`. Outputs in `plan/hy4-m2-m3/out/gates-v2/`. **No GPU, no servers, no commits; never edit
the existing drivers or verdicts** (make copies). The TP4 gates may still be running; don't touch their files.

## 1. Follow-up GPU driver (TP4, HIP 0-3; ~10 min, 2-3 server starts)

Copy `out/tp4-gates/scripts/tp4-gates.sh` into `gates-v2/scripts/followup.sh` running only:
- `t3-half-sabotage` (T=3 λ=0.5, sabotage drafter as in the TP2/TP4 `t2-half-sabotage`) with `gshort glong` (and
  `rshort rlong` if cheap), to be compared bit for bit with TP4's `t3-half-spec` artifacts in `out/tp4-gates/gpu/`
  (same YAML, same TP4 shape). If the TP4 run has no `t3-half-spec`, include it.
- `stock-spec` with `rshort` (calibrates the refeed tie on stock).
- ngram case with `glong` added (only if cheap; else say so).
Same safety as the source driver (lock, holder note, foreign-server refusal, stop every server, temps). Fixed
`spec-metrics.py` from `out/tp4-gates/scripts/`.

## 2. Revised Gate S verdict (`verdict-v2.py`), applied to TP2 (`out/loop-spec/gpu-fixed/`), TP4 (`out/tp4-gates/gpu/`)
and the follow-up artifacts. PM proposes; the owner approves before it replaces the old rule. Rules:
- **Rollback (hard):** spec vs sabotage bit-identical (tokens and every top-5 logprob, all positions, short + long) at
  T=2 and T=3. Any difference = FAIL (a real defect).
- **Shape drift (relative):** the loop's spec-off → spec-on shift in the top-2 gap (p90, p99, max over all
  prompts/positions) must not exceed stock's by more than 10% (state the tolerance; justify from DIAG's numbers).
- **Refeed:** miss count ≤ stock's/controls'; tie calibrated on stock's short refeed + controls (not one sample).
- **Long legs speculated** (drafts > 0) and acceptance like-for-like (same window) within 0.1 of stock.
- (A) unchanged. MISSING artifacts are reported as NOT RUN, not FAIL; a gate with a NOT RUN required item is incomplete.
Print one line per rule per TP and an overall `SPEC GATE v2 TP2: ...` / `TP4: ...`. Run it on what exists now
(TP2 + whatever TP4 has) and include the output in your report.

## 3. `gpu-check.md`: the follow-up command and pass conditions.

Report in the 10-line format.
