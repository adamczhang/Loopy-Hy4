# drift40: Gate S DRIFT on 40 prompts, GPU check (2026-12-03)

Gate S v2 at TP4 fails DRIFT on 10 prompts: the loop/stock ratios were T=2 p99 ×1.22 and T=3 p90 ×1.13, max ×1.20,
from 298-611 samples. This run repeats the measurement with 4× the prompts. **The rule is unchanged** (TOL 10%, p90,
p99 and max, the same measure and quantile as `gates-v2/scripts/verdict-v2.py`). The verdict copy adds bootstrap
intervals. Nothing has run on GPU. No server was started, nothing was committed, and no existing driver or verdict
was edited.

## Command (after the PM's GPU lane go)

    bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/scripts/drift40.sh \
      2>&1 | tee /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/drift40-tp4.log
    TP=2 bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/scripts/drift40.sh \
      2>&1 | tee /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/drift40/drift40-tp2.log

- **TP4** (default): HIP 0,1,2,3 = buses 03 06 09 20. Output goes to `drift40/gpu-tp4/`. The run takes 6 server
  starts at about 30 s each.
- **TP2**: HIP 0,2 = buses 03 09. Output goes to `drift40/gpu-tp2/`.
- **Safety**, copied from `followup.sh`:
  - The driver takes the heavy lock itself, or sees that a parent `flock` already holds it, and then writes the holder
    note.
  - It exits 2 if a radiance server it did not start is running.
  - It checks the card map, `ranks.txt` and the loop line, which must show "2 passes" or "3 passes" with damping 0.5.
  - Spec-off cases must have no drafter. Spec-on cases must serve `'dfly2' proposes 5`.
  - lib.sh `start_rad` pauses at 81°C.
  - It stops every server it starts, including on exit.
  - `so.sha256` records the hashes of the `.so` files, `spec-probe.py`, `spec-metrics.py`, `drift-probe.py` and
    `prompts.json`.
- At the end it runs `verdict-drift40.py --tp N` and writes `<out>/verdict-drift40.txt`. To read both TPs together
  with the old 10-prompt numbers, run `python3 -I drift40/scripts/verdict-drift40.py`.

## Estimate

- **TP4: about 12-13 min**, under the 15-minute target.
  - Starts: 6 × about 35 s, which is about 3.5 min.
  - Generation: at most about 9,000 tokens a case (8 original prompts of about 830 tokens, plus 32 × 256). The rates
    come from the gate's 1-client tput and are worst cases, since many prompts stop at EOS earlier:
    - stock-off at 108 tok/s takes about 85 s.
    - t2-off at 88 tok/s takes about 100 s.
    - t3-off at 74 tok/s takes about 120 s.
    - Each spec case at 136-200 tok/s takes about 45-65 s.
    - Total generation is about 8 min.
- **TP2: about 16-18 min**, because single-client decode is slower.

## Cases (each spec off and spec on, the same homes and YAMLs as the gates; YAMLs used in place)

| Case | Home | YAML TP4 (`tp4-gates/scripts`) | YAML TP2 | Env |
|---|---|---|---|---|
| stock-off | .home-stock | tp4-m350-nospec | keptn-port/scripts/tp2-m350-nospec | |
| stock-spec | .home-stock | tp4-m350-spec | loop-spec/scripts/tp2-m350-spec | |
| t2-half-off / -spec | .home-spec | tp4-m350-nospec-loop / spec-loop | keptn-port nospec-loop / loop-spec spec-loop | PASSES=2 DAMP=0.5 |
| t3-half-off / -spec | .home-spec | same | same | PASSES=3 DAMP=0.5 |

Each case runs a single step: `drift-probe.py` (gshort). It loads `spec-probe.py` in place and uses that file's own
`tokenize` and `complete` (cold prefix cache, temperature 0, seed 12345, top-5 logprobs). That means the 8 original
prompts send the same requests as the gate's `gshort`.

## Prompts (`drift40/prompts.json`, sha256 `e74f35bc…8cc1068`, written by `scripts/pick-prompts.py`)

There are 40 prompts in all:

- **The 8 from the original short leg** (not 10: the other 2 of the gate's 10 are the long leg):
  - G0 1-5, chat-style, at 128 tokens.
  - Code000 greedy 1-3 at 256 tokens.
- **32 from the M4 probe set** `m4-prep-v3/probe.jsonl` (split "probe", held out from training), at 256 tokens.
  - Math: 11 from MATH-lighteval, 6 at Level 4 and 5 at Level 5. Ids test/3327, 4915, 3568, 4463, 1170, 1191, 2251,
    1248, 4563, 3193, 3555.
  - Code: 10 from TACO, 2 per difficulty. Ids test/319, 614, 446, 854, 359, 913, 747, 448, 365, 516.
  - Reasoning: 11, one from each of the 10 task kinds plus a second modular_trace:
    - Procedural: bracket_completion/probe-40, deduction_order/probe-29, inventory_queries/probe-20,
      modular_trace/probe-1 and probe-2, route_rotation/probe-8, tracking_swaps/probe-37.
    - BBH: dyck_languages/160, formal_fallacies/53, geometric_shapes/181, word_sorting/137.
- **There is no chat bucket** in either `probe.jsonl` or `heldout.jsonl`, so G0's five prompts are the only
  chat-style ones.

## Verdict (`scripts/verdict-drift40.py`, printed per TP and per depth)

- **DRIFT (the v2 rule).** It reads only the short leg's 40 prompts and needs all 40 in each case, plus no driver
  failure in that case.
- **CI.** The 95% interval comes from a paired bootstrap over prompts: 4000 resamples, seed 40, with both sides
  pooled over the same draw. Prompts are the sampling unit because the positions within one generation are not
  independent. A position-level (iid) interval is printed beside it. The verdict prints whether each interval holds
  1.00 and 1.10. The CI is informational and does not change PASS or FAIL.
- **tail.** The top 3 shifts, with the prompt and position for each.
- **ctl.** A cross-start control: the 8 original prompts against the base run's `greedy-short` for the same case
  (`tp4-gates/gpu`, `loop-spec/gpu-fixed`). A mismatch means the restart changed the output.
- **Test (no GPU).**
  - `--old 4` and `--old 2` reproduce v2's numbers exactly: TP4 ×0.88/×1.22/×0.80 and ×1.13/×1.03/×1.20, FAIL; TP2
    ×0.88/×0.85/×0.71 and ×0.83/×0.77/×0.57, PASS.
  - A synthetic 40-prompt folder, built by copying the base files, runs end to end with `ctl` at 8/8.
  - Changing one top-5 logprob by 1e-6 makes `ctl` read 7/8 (`g0-2@7`).
  - A failed case makes that depth NOT RUN.
- **The old 10-prompt intervals already contain 1.00 for every TP4 ratio.** By prompt:
  - T=2 p99 ×1.22, interval [0.56, 1.37].
  - T=3 p90 ×1.13, interval [0.92, 1.50].
  - T=3 max ×1.20, interval [0.97, 1.20].

  So the TP4 failure is within sampling noise at n=10. The 40-prompt run is what settles it.
