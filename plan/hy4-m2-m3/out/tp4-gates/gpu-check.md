# TP4 Gate 1 + Gate S: GPU check (tp4-gates, 2026-12-03)

Gate 1 and Gate S at **TP4** (HIP 0,1,2,3 = buses 03 06 09 20; never HIP 4). Stock Radiance v2.4.1 and keptn r3.2
m350, same homes as the TP2 runs: `.home` (port, Gate 1), `.home-spec` (spec build, keptn `b22049d`, Gate S),
`.home-stock` (pristine r3.2). Every comparison is TP4 against TP4, and the checks match the TP2 runs.
Not run yet: no GPU was used, no server was started and nothing was committed.

## Command (after the PM's GPU lane go)

    bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/tp4-gates/scripts/tp4-gates.sh \
      2>&1 | tee /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/tp4-gates/gpu.log

- It takes the heavy lock itself (it waits behind `spec-check.sh`) and writes the holder note only after it has the lock.
  It refuses to start (exit 2) if a radiance server it did not start is running, for example pilot collection, so
  stop collection first. It stops every server it starts, including on exit. This was dry-tested: started beside the
  running TP2 server, it refused and left the holder note alone.
- `PART=g1` or `PART=gs` runs one gate only. `EXTRA=1` adds the informational cases (see "Skipped").
  `ART=<dir>` changes the output folder (default `out/tp4-gates/gpu/`).
- **Time:** about **25 min** for `PART=all` (19 server starts). The estimate is TP2's per-case times, with the
  probe steps scaled by the TP4/TP2 1-client speed (98.7 vs 60.3 tok/s) and about 45 s per start and stop. The
  range is 22-32 min. `PART=g1` takes about 9 min, `PART=gs` about 17 min, and `EXTRA=1` adds about 6 min.
- The TP4 load reads the ~100 GB m350 file. The driver pauses a start when any drive is at 81°C or higher (lib.sh).

## Files

`scripts/tp4-gates.sh` is the combined driver. It copies the case loops and steps of
`keptn-port/scripts/gate1-keptn.sh` and `loop-spec/scripts/spec-check.sh`. The originals were not edited.
The YAMLs `scripts/tp4-m350-{nospec,nospec-loop,spec,spec-loop,ngram-loop}.yaml` are
`m4-run/tp-test/tp4-s16-pin0.9.yaml` (tp 4, 16 seqs, expert-pin-top 0.9) with the kernels line and the
speculation keys of the matching TP2 YAML. Each pins `num-speculative-tokens` (0, or 5 for DFly2 and prompt lookup);
the driver checks the pin and `tp: 4`. The Gate 1 verdict is `keptn-port/scripts/verdict-keptn.py`, unchanged. The
Gate S verdict is `scripts/verdict-tp4-spec.py`, a copy of `verdict-spec.py` with the same gates and tie rules and
the TP4 case set. Both verdicts were checked on the TP2 artifacts and parse them without errors.

## Pass conditions (all must hold)

1. **Cards:** `gpu/card-map.txt` reads `HIP 0,1,2,3 -> buses: 03 06 09 20`. Every case's `ranks.txt` lists
   exactly four serving lines, `card 0000:{03,06,09,20}:00.0 rank 0..3`. The driver files `card-XX-not-serving`
   or `extra-card-serving` if they do not appear.
2. **Gate 1:** the last line of `gpu/verdict-gate1.txt` is `GATE 1 TP4: (a) PASS  (b) PASS`.
   - (a): stock → off and stock → t1 are 4/4 greedy and 5/5 traces.
   - (b): t1-controls → t2-zero is 4/4 and 5/5, and the t2-zero loop line is present.
   - The following are printed but do not set that line. They are still required:
     - determinism `identical` for stock, t2-half, t2-one and t3-half;
     - `R3 (T=2 within one miss of controls): yes`;
     - a loop line in every t2/t3 case.
3. **Gate S:** the last line of `gpu/verdict-spec.txt` is `SPEC GATE TP4: (A) PASS  (B) PASS`.
   - (A): stock-spec → off-spec, t1-spec and t1-controls-spec, and t1-controls-spec → t2-zero-spec, are all
     bit-identical.
   - (B): T=2 and T=3 at λ 0.5, spec on vs off, short and long prompts: every divergence is a near tie, using the
     tie calibrated on stock at TP4.
   - (B): refeed misses are near ties and within one of the controls count.
   - (B): determinism, plus both rejection storms (acceptance < 0.1 over more than 100 drafts).
   - (B): the long legs really speculated (drafts > 0).
4. **`gpu/failed` is empty.** By default no mixed or variant case runs, so any line in it is a real failure.

## Skipped at TP4 (and why)

- **TP1 case (`tp1-t2-half-spec`):** TP1 has a different shape from TP4, so it is not a TP4 question. Its TP2-run
  result stands on its own.
- **Prompt-lookup case (`t2-half-ngram`) by default:** the drafter runs on the host and does not depend on TP. TP4
  only changes the target model's verify pass, and the DFly2 cases plus the rejection storm cover that pass at TP4.
  `EXTRA=1` runs it, and the verdict then judges it exactly as at TP2.
- **Mixed-batch cases** (`mixed-*`, both gates) **by default:** these are informational at TP2. `mixed.py` fails its
  own null run, so they cannot gate. `EXTRA=1` runs them.
- **Loop-variant smoke cases (`variant-layer/reuse/every`) by default:** they check only that some text comes back,
  and they are not the pilot's configuration (block, fresh, anchor). `EXTRA=1` runs them.
- **Merged, not skipped:** Gate 1's `stock` and Gate S's `stock-off` used the same server at TP2 (`.home-stock`
  with the nospec YAML). At TP4 that server runs once with the steps of both
  (`parity det tput1 gshort glong`), and `gpu/stock-off` links to it.

## Bug found in the TP2 Gate S tooling (affects the run in progress)

`loop-spec/scripts/spec-metrics.py delta` looks up `radiance:draft_tokens_total` by its bare name. The server labels
every counter (`{model_name="hy4-flash",engine="0"}`), so every delta reads 0 drafts and acceptance `None`. As a
result the TP2 verdict's rejection-storm and long-leg checks fail for a tooling reason, whatever the engine did, and
(B) fails with them. The raw counters are saved in each case's `spec-metrics.jsonl`, so no GPU rerun is needed.
The fixed copy `out/tp4-gates/scripts/spec-metrics.py` (it sums each `_total` counter over its labels) gives these
TP2 results:

- stock-sabotage: 9215 drafts, acceptance 0.0.
- t2-half-sabotage: 19790 drafts, acceptance 0.0.
- stock-spec: 0.441.
- t2-half-spec: 0.416.
- stock-spec long leg: 830 drafts.

The TP4 driver uses the fixed copy. For TP2, the PM decides whether to re-derive the `{"from"…}` rows offline and
re-run `verdict-spec.py`.

## Risk

At TP4, speculation and the loop have not yet been started together at 16 seqs and expert-pin 0.9. Without
speculation, the tp-test start left 4.83 GiB unclaimed a card, and the engine sizes the KV cache inside its budget.
A start that does not fit shows up as `CASE:start` in `failed`, with the memory lines in `server.try*.log`. The
fallback is to lower `max-num-seqs` to 8 in all five YAMLs together, so every TP4 comparison keeps one shape.
