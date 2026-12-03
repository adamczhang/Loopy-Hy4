# Gate S follow-up + verdict v2: GPU check (gates-v2, 2026-12-03)

Closes the two gaps in `gates-diag/DIAG.md` section 5: T=3 has no rejection-storm case, and the refeed tie was set by
one sample. It also proposes the revised Gate S rule (`scripts/verdict-v2.py`). **The rule is a proposal: the PM
proposes it and the owner approves it before it replaces `verdict-spec.py` / `verdict-tp4-spec.py`.** Those files and
their verdicts are unchanged. Nothing has run on GPU yet. No server was started and nothing was committed.

## Command (after the PM's GPU lane go, after `tp4-gates.sh` has finished)

    bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/scripts/followup.sh \
      2>&1 | tee /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/gates-v2/followup-tp4.log

- **TP4** (default): HIP 0,1,2,3 = buses 03 06 09 20, base run `tp4-gates/gpu/`, output `gates-v2/gpu-tp4/`.
  **About 8-10 min, 3 server starts.** Each TP2 case took 2-3.5 min including the start, and TP4 probes run faster.
- **TP2** (recommended as well; TP2 has the same two gaps): `TP=2 bash followup.sh 2>&1 | tee .../followup-tp2.log`.
  HIP 0,2 = buses 03 09, base `loop-spec/gpu-fixed/`, output `gates-v2/gpu-tp2/`, about 9-11 min.
- `NGRAM=0` drops the prompt-lookup case (saves about 3 min). `RREFEED=0` drops rshort/rlong from
  `t3-half-sabotage` (saves about 1 min).
- Safety comes from `tp4-gates.sh`, copied unchanged: the driver takes the heavy lock itself and then writes the
  holder note. It refuses to start (exit 2) beside a radiance server it did not start. It checks the card map and
  every `ranks.txt`, stops every server it starts (including on exit), and pauses starts at 81°C (lib.sh `temps`).
  It calls the fixed `tp4-gates/scripts/spec-metrics.py` and `loop-spec/scripts/spec-probe.py` in place and records
  their sha256 with the `.so` hashes in `so.sha256`.

## Cases

| Case | Home / YAML | Steps | Why |
|---|---|---|---|
| `stock-spec-fu` | `.home-stock`, spec | gshort rshort | rshort: stock's short refeed for the tie. gshort: cross-start control, must equal the base `stock-spec` bit for bit. |
| `t3-half-spec` | `.home-spec`, spec-loop, T=3 λ=0.5 | as tp4-gates | **only if** the base has no `t3-half-spec/greedy-{short,long}.json` |
| `t3-half-sabotage` | same + `RADIANCE_HY4_DFLY_SABOTAGE=1` | gshort glong rshort rlong | T=3 rollback: bit for bit against `t3-half-spec` |
| `t2-half-ngram` | `.home-spec`, ngram-loop, `RADIANCE_HY4_DFLY=0` | parity tput1 gshort **glong** rshort rlong | informational; adds the long leg it lacked |

At the end the driver runs `verdict-v2.py --tp N <base> <out>` into `<out>/verdict-v2.txt`. A case is read from the
last folder that has it, whole case at a time, never file by file. The follow-up's stock case has its own name
(`stock-spec-fu`), so the base `stock-spec` stays the calibration for the drift rule.

## Verdict v2 rules (`python3 -I scripts/verdict-v2.py` runs both TPs from the default folders)

Every rule prints PASS, FAIL or NOT RUN. A missing artifact is NOT RUN, not FAIL. A TP with any required item
NOT RUN is **INCOMPLETE**.

- **(A)** is unchanged from v1.
- **ROLLBACK (hard).** `t{2,3}-half-spec` against `t{2,3}-half-sabotage`, short and long, 10/10 prompts: the token
  ids and every top-5 `(token, logprob)` pair must be equal at every position. The sabotage case must be a real
  storm (acceptance < 0.1 over > 100 drafts). Any difference is FAIL.
  - When the two cases come from different runs, the `.home-spec`/`.home-stock` `.so` hashes must match, or the item
    is NOT RUN.
  - The `stock-spec-fu` control is printed next to it. If that control differs, a cross-run difference may be restart
    drift: run `t3-half-spec` again in the follow-up session before calling it a defect.
- **DRIFT (relative).** This rule uses `gates-diag/scripts/dist.py`'s measure over the shared prefix, all positions,
  with no cap. The loop's spec-off to spec-on p90, p99 and max must each be **≤ 1.10 ×** stock's, at T=2 and T=3.
  - **Why 10%.** At TP2 the loop sits at 0.71-0.88 of stock on every statistic (below). That leaves 12-29% headroom
    for a run-to-run change in the tail. Read with n = 350-600 positions, p99 is about the 4th-6th largest value, so
    it is noisy.
  - **Bias.** The loop's shared prefixes are shorter (n 406/347 against 574), which slightly favors it on max.
  - This rule only checks that the shape effect stays stock-sized. ROLLBACK is the rule that catches a defect.
- **REFEED.** Each set's miss count must be ≤ the larger of `stock-spec`'s and `t1-controls-spec`'s, and every miss
  margin must be ≤ the tie.
  - The tie is the max of two things: the reference miss margins, and the p99 of stock's off-to-spec gap shift at
    near ties (off gap < 1 nat).
  - It needs stock's short refeed and at least 50 near-tie samples. With the TP2 data the tie would be 0.830, from
    n = 58, against misses of 0.239 and 0.249.
- **LONG.** Every DFly2 case's long leg drafted (drafts > 0). The loop's acceptance must be within 0.1 of
  `stock-spec`'s in the same window: the 1-client tput window and the long leg.
- **DET** (carried over from v1): `stock-spec`, `t2-half-spec` and `t3-half-spec` must be identical twice.
- **DRIVER:** no driver failure in a required case. Mixed and TP1 failures are listed but do not gate.

## Pass conditions (all must hold, per TP)

1. `gpu-tp4/card-map.txt` reads `HIP 0,1,2,3 -> buses: 03 06 09 20`, and every case's `ranks.txt` has four serving
   lines. For TP2: `HIP 0,2 -> buses: 03 09`, two lines.
2. `gpu-tp4/failed` is empty.
3. `gpu-tp4/verdict-v2.txt` shows ROLLBACK T=3 PASS with storm acceptance < 0.1, and the cross-start control is
   `identical`.
4. Its last line reads `SPEC GATE v2 TP4: ... => PASS`. INCOMPLETE means a required artifact is still missing. The
   line names it.

## Today's output (`verdict-v2-now.txt`, before any follow-up run)

- **TP2: INCOMPLETE.** (A) PASS, DRIFT PASS, DET PASS, DRIVER PASS. The open items:
  - ROLLBACK: T=2 PASS (1362 positions bit-identical, 19,790 drafts at acceptance 0.0); T=3 NOT RUN.
  - REFEED: NOT RUN, because there is no stock short refeed.
  - LONG: NOT RUN, because there is no `t3-half-sabotage`.
  - Acceptance is like for like: 0.197/0.223 against 0.191 (tput window) and 0.428/0.397 against 0.419 (long leg).
- **TP4: INCOMPLETE.** Gate S is still running (at `t1-spec`). Stock off to spec drift is already n=611, p90 0.461,
  p99 0.990, max 1.627.
- **Test.** I copied the TP2 `t3-half-spec` greedy files as a fake sabotage case and added a stock refeed. TP2 then
  read PASS on every rule. Changing one top-5 logprob by 1e-6 turned ROLLBACK into FAIL (`pf6@128`). Removing the
  stock refeed turned REFEED into NOT RUN.
