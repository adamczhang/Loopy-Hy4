# GPU check: stock Radiance v2.4.1 + keptn r3.2 Hy4 loop port, m350 TP2 (HIP 0+2)

**Status:** not run. The PM schedules this after an Opus review of `port.diff`. Run it only after the GPU lane go.

**Origin:** the same cases and checks as the fork's Gate 1 (`plan/hy4-serve-g0/out/m1-runner/gate1/`, which passed on u3 and on m350 (b)), moved to the stock engine and keptn's plugin.

**Driver:** `scripts/gate1-keptn.sh`, scored by `scripts/verdict-keptn.py` into `gate1/verdict.txt`.
- It reuses m1-runner's `lib.sh`, `probe.py`, `checks.py` (resume, refeed) and `mixed.py` unchanged.
- It applies recheck fixes R1-R3 and R5 and allows one start retry.

## Exactly what runs

| Item | Value |
|---|---|
| Engine | `/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance`: stock tag `v2.4.1`, ABI 46, unmodified, built with ROCm core-10.2 |
| Port home | `keptn/.home`: stock `radiance_home` symlinked, minus stock `libr4d.so`, plus the built `hyv4flash.so` (`1c05052a…`), `libr4d_hy4flash.so`, `exl3i.so` and `hy4loop.so`, minus `libr4d_ricursive.so` |
| Stock-plugin home | `keptn/.home-stock`: the same files, but with the pristine `exl3-2.4.1-r3.2` `hyv4flash.so` (`82b46981…`) and no `hy4loop.so` |
| How the homes are built | `make-homes.sh`, the same recipe as m1-runner's r3.1 G0 home. `rad-info --plugins` loads both cleanly, and they differ only by `hy4loop` |
| Base YAML | `scripts/tp2-m350-nospec.yaml`, kernels `libr4d_hy4flash,libavx,exl3i` |
| Loop YAML | `scripts/tp2-m350-nospec-loop.yaml`, the base plus `hy4loop` in the kernels line |
| Both YAMLs | m350 `.rad`, `tp: 2`, `num-speculative-tokens: 0`, ctx 32768, batch 2048, 8 seqs, KV bf16, `expert-pin-top: 0.62`, `host-pool-mib: 26000`, ngram in RAM, `mm-max-patches: 0`, keptn chat template, port 18381 |
| Where the YAML comes from | `radiance-exl3-oot/runs/m350-tune/base.yaml` (stock + r1, served m350 at TP2 on 2026-12-01), minus speculation. No `tp-wire`: one `wht6` start stopped before serving on 2026-12-01 |
| Environment | `HIP_VISIBLE_DEVICES=0,2` (buses 03 and 09; the driver greps both), `RADIANCE_HY4_ENGRAM_EPS=f32`, `OMP_NUM_THREADS=4`, ROCm core-10.2 (from m1-runner `env.sh`) |
| Loop variables | `RADIANCE_LOOP_PASSES`, `_DAMP`, `_CORE` (default 11-20), `_MODE`, `_ROUTE`, `_ENGRAM`, `_GRAPH`. Same names as the fork |
| Loop note | in `/graph` (`notes`), not in the log; the driver saves it to `<case>/loopline.txt` |

## Cases (in order) and pass conditions

| Case | Home / YAML | Environment | Steps | Pass condition |
|---|---|---|---|---|
| `stock` (**G0 hash run**) | stock / base | none | parity, tput1 | Records the 4 greedy sha256 hashes and 5 G0 traces of the pristine r3.2 plugin; the verdict prints them |
| `off` (Gate 1 **(a)**) | port / base | none | parity, tput1 | 4/4 greedy, 5/5 traces equal to `stock` |
| `t1` (Gate 1 **(a)**) | port / base | `PASSES=1` | parity | 4/4 greedy, 5/5 traces equal to `stock` |
| `t1-controls` | port / loop | `PASSES=1 GRAPH=1` | parity, tput1, resume, refeed | No loop note; this run is also the controls null run for R3 and resume |
| `t2-zero` (Gate 1 **(b)**) | port / loop | `PASSES=2 DAMP=0` | parity, tput1 | 4/4 greedy and 5/5 traces bit-identical to `t1-controls`. Note: `Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor` |
| `t2-half` | port / loop | `PASSES=2 DAMP=0.5` | det, tput1, resume, refeed | G0 ×2 identical (text, tokens, logprob bits). **R3 refeed:** T=2 is within one miss of controls |
| `t2-one` | port / loop | `PASSES=2 DAMP=1` | det | Deterministic; no `loop_lerp` declared |
| `t3-half` | port / loop | `PASSES=3 DAMP=0.5` | det, tput1 | Deterministic at T=3 |
| `variant-layer`, `variant-reuse`, `variant-every` | port / loop | T=2, λ=0.5, plus `MODE=layer` / `ROUTE=reuse` / `ENGRAM=every` | smoke ×2 | Coherent answer, no error, hang or crash |
| `mixed-controls` | port / loop | `PASSES=1 GRAPH=1 LOG_STEPS=1` | mixed | Null run: shows what mixed batching does with no loop |
| `mixed-t2-half` | port / loop | `PASSES=2 DAMP=0.5 LOG_STEPS=1` | mixed | Real mixed steps are logged, and the outcome matches the controls null run's (the fork saw logprob-bit drift in both) |

**1-client tok/s:**
- Probe c1 (256 tokens) and `probe.py tput --clients 1` (128 tokens) for `stock`, `off`, `t1-controls`, `t2-zero`, `t2-half` and `t3-half`.
- For reference, the fork on m350: 55.9 at T=1 and 43.9 at T=2.
- keptn r2 on stock reported 107.5 tok/s combined, with speculation on; it is off here.

**Memory:** VmHWM and VRAM used per card, before, after load and at the end of each case (`memory.txt`).

**Estimated run:** 13 server starts, about 25-45 minutes. The stock m350 load was 25-30 s on 2026-12-01; parity probes take 8-14 minutes in total.

## Run (after the GPU lane go; nothing else on HIP 0+2)

```bash
OUT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/keptn-port
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
findmnt /run/media/adam-zhang/LAB; findmnt /run/media/adam-zhang/SERVE; pgrep -fa bin/radiance   # must be empty
# Only if keptn changed since this report: rebuild and refresh the homes (CPU, under the lock).
flock -x $LOCK ninja -C /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/build-hy4loop -j32 && bash $OUT/make-homes.sh
flock -x $LOCK bash $OUT/scripts/gate1-keptn.sh 2>&1 | tee $OUT/gate1.log   # writes $OUT/gate1/<case>/, verdict.txt
```

- The script stops every server it starts (`stop_rad` on each case and on exit).
- It pauses at 81°C and resumes at 75°C.
- The verdict's last line is `GATE 1: (a) PASS|FAIL  (b) PASS|FAIL`.
- Determinism, R3, mixed, variants, tok/s and memory are reported above that line.

## Risks to watch on the first start

- **Host RAM:** the base config served m350 with speculation on, so it should fit with speculation off. Read VmHWM in `stock/memory.txt`. If a start runs out of memory, lower `host-pool-mib` in both YAMLs by the same amount.
- **Repeat KV:** each extra pass adds 10/42 of the attention, index and tail KV, plus `loop_prev` (T×12288 BF16, 48 MiB at 2048 tokens). If the T=3 start refuses for VRAM, the fix is ctx 16384 in the loop YAML, and only for T=3.
- **Missing kernel op:** `loop_lerp` is missing whenever `hy4loop` is left off the kernels line and λ<1. The plugin then refuses with "cast / loop_lerp (add hy4loop to kernels)".

## CPU item (already run here)

```bash
python3 -B /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn/plugins/hyv4flash_exl3/tests/hy4_loop_adapter_parse.py \
    /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/m1/.cache/adapters/{zero,random}.safetensors
```

Both parse as 716 F32 tensors with 64,948,288 parameters each, core 11-20. The test is in CTest as `hy4_loop_adapter_parse`.
