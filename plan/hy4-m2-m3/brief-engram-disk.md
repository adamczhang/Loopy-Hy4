# Brief: engram-disk (Opus) — driver for the Engram-on-disk + host-pool-0 check at TP4

Read `brief-common.md` in this folder first, then `out/hostram/REPORT.md` (the findings this acts on). Output:
`plan/hy4-m2-m3/out/engram-disk/` (YAMLs, `check.sh`, `gpu-check.md`). **No GPU, no servers, no commits** — the PM
runs the GPU step. CPU dry checks only. The TP4 gates are on the GPUs now; never touch their files.

## What to build (hostram's recommendation, owner-approved direction: cut system RAM, Engram tables on disk)

1. YAMLs from `out/tp4-gates/scripts/tp4-m350-nospec.yaml` and `tp4-m350-nospec-loop.yaml` with
   `ngram-placement: disk=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.cache/engram` and `host-pool-mib: 0`
   (TP4). Make sure `.cache/` is git-ignored at the repo root (add it to `.gitignore` if not; say so). Also a TP2 pair
   (HIP 0,2, buses 03 09) from the TP2 Gate 1 YAML with disk placement only (keep its host pool; experts live there).
2. `check.sh` (takes the heavy lock itself, holder note after locking, refuses beside a foreign server, stops every
   server it starts, reads drive temps before the first start and stops if any NVMe ≥ 81°C):
   - A: TP4 `ram` baseline (current YAML) vs TP4 `disk`+pool-0: startup log shows the n-gram tables on disk and the
     pinned total; greedy probe (the Gate 1 G0 probe/greedy prompts) must be **identical**; tok/s at 1 and 16 clients,
     disk cold (first start) and warm (second start); MemAvailable and VmRSS/VmLck sampled every 10 s.
   - B: TP4 `nospec-loop` with disk+pool-0 at T=2 λ=0.5: starts, greedy identical to the same loop case on `ram`.
   - C: TP2 `disk` vs TP2 `ram`: greedy identical; tok/s at 1 and 8 clients; MemAvailable.
   Use existing probe/greedy tools from `out/keptn-port/scripts/` or `out/tp4-gates/scripts/`; don't invent new metrics.
3. A verdict script printing one table: case, pinned GiB, min MemAvailable, startup s, tok/s 1/16 (or 8), greedy
   identical yes/no.
4. `gpu-check.md`: command, time estimate (target ≤ 20 min; the first disk start writes ~60 GiB to the Ubuntu NVMe),
   pass conditions.

Report in the 10-line format.
