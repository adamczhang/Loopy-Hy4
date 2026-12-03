# engram-disk GPU check: Engram tables on disk + TP4 host pool 0 (2026-12-03)

Acts on `out/hostram/REPORT.md` section 4. No plugin or stock edits: config only. Desk-checked (bash -n, py_compile,
YAML diff guard, verdict on stand-in data from `tp4-gates/gpu`); not yet run on GPU.

## Command (after the PM's GPU lane go; the TP4 gates must be finished)

    bash /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/engram-disk/scripts/check.sh

- It takes the heavy lock itself (or runs under a parent `flock -x heavy.lock`), writes the holder note, refuses
  beside a radiance server it did not start, checks the card map (HIP 0,1,2,3 = 03 06 09 20; HIP 0,2 = 03 09), and stops
  every server it starts.
- Drive temps: stops before the first start, and between cases, if any NVMe reads 81 °C or more.
- `PART=a|b|c` runs one part; `ART=<dir>` moves the output (default `out/engram-disk/gpu/`).
- Verdict alone: `python3 -I scripts/verdict.py out/engram-disk/gpu`.

## Files

- `scripts/tp4-nospec-{ram,disk}.yaml`, `scripts/tp4-nospec-loop-{ram,disk}.yaml`: copies of the TP4 gate YAMLs.
  The disk copies change two lines only: `ngram-placement: disk=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.cache/engram`
  and `host-pool-mib: 0`.
- `scripts/tp2-nospec{,-loop}-{ram,disk}.yaml`: copies of the TP2 Gate 1 YAMLs. The disk copies change the placement
  line only; the 26000 MiB pool stays, because it holds 24.5 GiB of experts at TP2. The TP2 loop pair is for later use;
  check.sh does not run it.
- check.sh diffs each pair and refuses if the pair differs in anything else.
- `.cache/` is already git-ignored at the repo root (`/.cache/` and `.cache/` in `.gitignore`); no change made.
- The engine does not create the directory itself; check.sh runs `mkdir -p`.
- The first disk start writes `ngram-<id>.bin` files (about 60.3 GiB in total) and keeps them for later starts. Each
  id comes from the container's path, size and mtime, so TP2 and TP4 share the files. Deleting them is the PM's call.

## Cases (one lock hold, about 15 min, 20 at most)

- **Per case:** start, then the Gate 1 parity step:
  - `reference/tools/probe.py c1,greedy`;
  - m1 `probe.py g0 --reps 1 --logprobs`;
  - m1 `probe.py tput` at 1 client and at 16 clients (TP4) or 8 (TP2).
- **Sampling:** a sampler writes MemAvailable, the server's VmRSS and VmLck, and the hottest NVMe to `mem.tsv` every 10 s.

| case | config | steps | estimate |
|---|---|---|---|
| a-ram | TP4 ram, pool 26000 (gate YAML) | parity, tput 1/16 | ~1.5 min (28 s start) |
| a-disk-cold | TP4 disk + pool 0, **first start fills ~60 GiB** on the Ubuntu NVMe | parity, tput 1/16, 16 again | ~3-4 min |
| a-disk-warm | same, file present | parity, tput 1/16, 16 again | ~1.5 min |
| b-ram / b-disk | TP4 loop YAML, T=2 λ=0.5 | parity | ~1.5 min each |
| c-ram / c-disk | TP2 HIP 0,2, ram vs disk (pool kept) | parity, tput 1/8 (disk: 8 again) | ~2 min each |

- **Start time:** ram starts may be slower than the gates' 28 s once the 60 GiB of pinned tables has pushed the
  container out of page cache.
- **Cold fill:** read from SERVE, written to the Ubuntu drive. Expect about 30-90 s; the log line
  `n-gram table read from .../ngram-*.bin (..., filled from the container, N s)` gives the exact time.

## Pass conditions (the verdict prints `ENGRAM-DISK: PASS` or `FAIL`, plus one table)

1. Every case starts on exactly its cards; no failed step; no server died.
2. **Startup log, disk cases:**
   - `placement: n-gram table (60.24 GiB) disk: as asked`;
   - at least one `n-gram table read from /run/media/.../.cache/engram/ngram-*.bin` (a-disk-cold also shows
     `filled from the container`; the warm cases do not);
   - no "direct I/O" refusal.
   The ram cases show `... ram: as asked`.
3. **Pinned** ("pinned by this process" in the startup report): TP4 disk cases ≤ 14 GiB (hostram: ~10.5 GiB, down from
   96.1); c-disk ≤ 36 GiB (~30.7, down from 90.9). The table also lists max VmLck and min MemAvailable.
4. **Greedy identical** to the same case on ram, by Gate 1's standard: 4/4 code000 greedy sha256 and 5/5 G0 traces
   including logprob bits. This covers a-disk-cold and a-disk-warm vs a-ram, b-disk vs b-ram, and c-disk vs c-ram.
   The table also gives the match without logprob bits, which tells a token change apart from a last-bit one.
5. **Speed is informational,** printed as % against ram. A line is flagged if it is more than 10% slower. keptn's warm
   TP2 figure was -3.6%. The 16-client cold row-cache cost is the unknown this measures.
6. B's loop note reads `Hy4 loop: layers 11-20, 2 passes`.

## Risks to watch

- The Engram EPS is f32 (`RADIANCE_HY4_ENGRAM_EPS=f32`). keptn's "greedy equal" was measured on its own settings, so a
  greedy miss here could come from the host gather's scale or EPS path; the without-bits count tells which kind of
  miss it is.
- The host op with the loop (B) is untested upstream.
- The plain `disk` placement (reading the SERVE container directly) is not run. hostram advises trying it only if
  someone wants it; a "direct I/O" refusal would mean ntfs3 cannot serve it.
