# Brief: hostram (Opus) — where m350's system RAM goes, and can the Engram tables stay on disk

Read `brief-common.md` in this folder first. Output: `plan/hy4-m2-m3/out/hostram/REPORT.md`. **Desk only: no GPU, no
servers, no edits, no commits.** Read-only on keptn (`/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn`,
tag `exl3-2.4.1-r3.2` + our branches) and stock Radiance (`/run/media/adam-zhang/LAB/Projects/Radiance`, source+docs).

## Facts (PM, 2026-12-03 ~11:50 AM)

- m350 container (`plan/hy4-serve-g0/out/mseries-train/rad-info-v-m350.txt`): 129.5 GiB. Routed experts ~60.9 GiB;
  **Engram tables 60.24 GiB = 4 × 15.06 GiB** (`blk.{1,11,21,31}.engram_table.weight`, fp8_e4m3, 164,999,008 × 96);
  attention/norms ~4.9 GiB.
- A TP2 server (expert-pin-top 0.62, 2 × 32 GB cards full): **VmRSS 94.7 GB, RssAnon 94.5 GB, VmLck 92.8 GB,
  RssFile 0.14 GB** — everything is copied into locked anonymous memory; nothing is served from the file mapping.
  Gate S peak VmHWM 90.6-91.6 GiB per case.
- TP4 (HIP 0-3, pin 0.9 and 1.0, 27.5 GB per card): MemAvailable **11 GiB** vs 18 GiB at TP2, same 16 seqs. Pinning all
  experts (1.0) did not lower host use. The TP4 gates now running log `out/tp4-gates/mem.log` (avail + radiance RSS
  every 30 s) and per-case VmHWM in `gpu.log`; fold them in when they land.
- Owner's view (Adam): with the experts on the cards there should not be this much system RAM in use; the Engram
  n-gram tables could live on disk (lookups are sparse: a few 96-byte rows per head per token).

## Questions (file:line evidence)

1. Account for the host RAM at TP2 and TP4: Engram tables, a host copy of the experts (kept even when pinned on the
   cards?), staging/pinned buffers per rank, KV, other. Which part grows from TP2 to TP4, and why?
2. Engram tables: how does keptn's plugin load and look them up (host? card? `RADIANCE_HY4_ENGRAM_AHEAD`)? Is there an
   existing option (plugin env/YAML key, stock Radiance mmap/mlock/host-resident setting) to serve them from the file
   mapping / page cache instead of locked anon memory? Lookup cost if served from NVMe page cache (SERVE drive).
3. Experts: when all are pinned on the cards, does the plugin still keep (and lock) host copies? Any option to drop them?
4. Recommendation: the settings that cut host RAM most with **no plugin or stock edits**, the expected host RAM at
   TP2 and TP4, any speed cost, and the GPU check to verify (TP4, ~10 min). If only a plugin change would do it, say
   what and how big, and flag it for the PM (our keptn branch, never upstream).

Report in the 10-line format.
