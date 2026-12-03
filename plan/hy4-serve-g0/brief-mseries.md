# Brief: switch the base model from IQR-V4 u3 to keptn's EXL3-V3 m-series? (decision research)

First read `brief-common.md` in this folder (project, rules, report format). The owner wants a big decision now:
**is the EXL3-V3 m-series the natural successor to u3 for this project, and would switching make things easier?**
Give every impact, good and bad, with evidence. Facts with sources (file:line, command output, URL) apart from
estimates (mark *est.*).

## Where we are (2026-12-03)

- **Serving:** u3 (`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad`, 129 GB)
  runs only on Code000's engine fork. Stock Radiance 2.4.1 + keptn's plugin r3.1 (`09d77fc`, vendored in our
  `plugin/`) refused u3 (no kernel for u3's routed-expert gate_up codes). Our loop is ported onto the fork at
  `c9e93c74` → commit `de153052` on branch `hy4-loop/port-c9e93c74` in
  `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9` (built; Gate 1 passed: T=1 = stock,
  T=2 λ=0 = controls T=1 bit for bit; 1-client 70 / 56 / 48 tok/s at T=1/2/3; host RAM peak ~108 of 121 GiB).
  Path A (the same loop on keptn's plugin, for stock 2.4.1) is in `plugin/` (branch `plugin` merged), unbuilt.
- **Training decision (owner):** train u3-native: the frozen base and the T=1 teacher are the served quant. Research
  for u3: `out/u3-native/REPORT.md` (engine host decoder `enc_decode_rows`, `lq_grid.cpp:1196`; numpy probe decoded
  layer 11's 5 formats; ~6 agent-days of trainer work; MI300X fit ~124 GB at 16k microbatch).
- **u3 upstream:** keptn renamed the repo to hy4-flash-exl3 and purged the IQR files; our SERVE copy is the only one.
- **The m-series** (`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/`, README.md is the model card):
  m300 120.9 GiB (KL 0.0239), m350 129.5 GiB (KL 0.0128), m410 139.9 GiB (KL 0.0073), m450 146.8 GiB (KL 0.0059);
  keptn's table lists u3 at KL 0.0178 on the same harness (but `hy4-flash-iqr-v4/kl-stats.md` says u3 0.0384 at
  TP4 with a CPU fp32 reference — reconcile). Card says: stock 2.4.1 + plugin bundle `exl3-2.4.1-r1`, tested TP2
  on 2x R9700, m350 52.5 tok/s single stream. Routed experts EXL3-V3 trellis codebook `mad`; shared trunk u5 trellis
  / i8. The c9e93c74 commit list includes "EXL3-V3 support" (`out/m1-runner/engine/hyv4flash-diffstat-855f2b6b-c9e93c74.txt`).

## Owner rules for this work

Lanes as in brief-common: GPU and heavy steps under the shared lock, one at a time, HIP 0 idle check, never HIP 4,
drive temps (pause at 81°C), stop every server you start, no writes into Code000's or keptn's checkouts, no push, no
commits, no spending or sign-ups. Downloads only if essential and only to `SERVE/models/hf/<owner>/<repo>/` with the
library updated (ask the PM first).
