# hostram: where m350's system RAM goes, and whether the Engram tables can stay on disk (2026-12-03)

Desk only: I read source and existing logs. No GPU was used, no server was started, nothing was edited or committed.
Evidence comes from the servers' own startup accounting in `out/m4-run/tp-test/{tp2-s16,tp4-s16-pin1.0}/server.try1.log`
(same YAML shape as the gates), stock Radiance 2.4.1 source, and keptn r3.2 (`keptn/`, branch `hy4-loop/port-r3.2`).

## 1. Accounting: all of it is pinned memory we asked for

Both servers say `ngram-placement: ram` and `host-pool-mib: 26000` (e.g. `out/tp4-gates/scripts/tp4-m350-spec.yaml:15,20`).
The engine reports "pinned by this process" as **90.89 GiB at TP2** and **96.10 GiB at TP4**. That is VmLck, and it is
the whole RSS. These items add up to it within 0.1 GiB:

| item | TP2 | TP4 | source |
|---|---|---|---|
| Engram tables, pinned copy the cards read (4 x 14.75 GiB codes + 4 x 0.31 GiB scales) | 60.24 | 60.24 | log: "n-gram table copied into pinned memory the cards read"; `Radiance/core/engine.h:424` (copy_table, `card` = RAD_MEM_HOST_MAPPED) |
| host pool = `host-pool-mib`/tp + token embedding 0.69 GiB, **per rank**, allocated in full at start | 2 x 13.39 = 26.78 | 4 x 7.04 = 28.16 | log `host_pool ... budget`; `Radiance/core/mem/pools.cpp:175,227` (`host_.init(..., hp, RAD_MEM_HOST_MAPPED)`); `core/config.cpp:1806` (divided by tp) |
| prefix-cache checkpoint store (112 slots x 17.41 MiB **a rank**) | 3.81 | 7.62 | log "checkpoint slots: auto ..." |
| step staging ring (49.9 MiB a rank) | 0.10 | 0.20 | log "step batch" |
| **sum / engine-reported pinned** | **90.93 / 90.89** | **96.22 / 96.10** | |

- **Experts:** at TP4 every routed expert is on the cards ("mover: 0 slab slots ... 17.64 GiB static vram";
  "weights by tier VRAM 17.62 GiB, host pool 708 MiB" = only the embedding). **No host copy of the experts is kept.** The
  ~25.4 GiB of pool is pinned anyway and holds nothing. That is why `expert-pin-top 1.0` changed nothing: pin-top
  only decides which experts stay on the card, not the pool size. At TP2 the pool is used: 12.25 GiB of experts a rank
  live in it ("note experts-from-host").
- **KV** is entirely in VRAM. It takes no host RAM.
- **TP2 to TP4 grows by +5.2 GiB pinned.** The checkpoint store doubles (+3.81), because each rank keeps its own 17.41
  MiB snapshot a slot. The token embedding copy is per rank (+1.38). The staging ring is per rank (+0.1). The other
  ~2 GiB of MemAvailable gap (11 vs 18 GiB) is the unpinned per-device ROCm runtime and process overhead of two more
  ranks. That part is inferred, not measured item by item.

## 2. Engram tables: an existing option serves them from disk with no edits

- **How they load:** `keptn/plugins/hyv4flash_exl3/hyv4flash_engram.h:174-205` declares each table as a model-level
  vocabulary weight (`RAD_ACCESS_VOCAB`). Stock Radiance's planner then places it according to `--ngram-placement`
  (`Radiance/core/config.cpp:132`). The value `auto|vram|ram|disk` sets where it goes:
  - `ram` copies the table into pinned memory that libr4d's device gather reads over PCIe. This is our current setting.
  - `disk` puts the table on the mapped tier. A host kernel gathers its rows from the container
    (`Radiance/spec.md:840-853`).
  - `disk=DIR` first copies the table to its own file in DIR, then reads from that file.

  `RADIANCE_HY4_ENGRAM_AHEAD` only controls hashing of read-ahead ids during prefill (`hyv4flash_engram.h:25-38`). It
  has nothing to do with placement.
- **The disk path for Hy4 already ships in keptn r3/r3.2.** The kernel is `hy4_host_embed_lookup_q` in
  `keptn/plugins/libr4d_hy4flash/r4d_rows.cpp:6959`, implemented in `r4d_host_ngram.cpp`:
  - it reads per-row FP8 scales;
  - it keeps a shared row cache of 2^19 rows, 8-way CLOCK (`:346-347`), which is tens of MB;
  - it reads with O_DIRECT through io_uring, falling back to pread;
  - it declares `rad_kernel_fetches_rows`, so it bypasses the page cache. The table never shows up in RSS or page cache.

  keptn measured it on m350 at TP2 (`keptn/CHANGELOG.md:47,55,65`): **-59.1 GiB host RAM (88.65 -> 29.55 GiB)**,
  startup 2.2x faster (348 s -> 156 s), warm decode 79.97 tok/s (**-3.6%** vs ram), and greedy output exactly equal to ram.
- **Lookup cost:** each token needs 4 Engram layers x 16 heads = 64 rows of 96 B, about 64 random reads when the cache
  misses. The batch's misses go out together through io_uring, and the NVMe answers about one read latency (~50-100 us)
  per gather. Two costs are **unmeasured** and need the GPU check:
  - 16 seqs with DFly2 (about 96 tokens a step, up to ~6k reads a step cold) on diverse prompts, where the row cache
    hits less often;
  - the host op's sync points, 4 a step.

  keptn's -3.6% came from a warm cache.
- **Risks:**
  1. The container sits on SERVE, which is **ntfs3**. The kernel refuses any file that cannot do direct I/O
     (`r4d_host_ngram.cpp:329-337`, error message "requires a local filesystem with direct I/O"). keptn's ntfs3 status
     is not recorded.
  2. SERVE dropped off the bus twice under heavy load. Hours of pilot collection would add sustained random reads to it.

  Both risks go away with `ngram-placement: disk=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.cache/ngram`.
  That puts a one-time ~60 GiB file on the ext4 Ubuntu drive, which has 3.4 TiB free. The file must stay out of git.
- **Loop graph:** `RADIANCE_LOOP_GRAPH` refuses speculation (`hyv4flash.cpp:1105`). Nothing in the source says a
  host-op Engram breaks it, but that combination is untested. The anchor Engram at layer 11 is gathered once per token,
  not once per pass.

## 3. Experts

The plugin keeps no host copy of experts that are on the card. At TP4 the pool holds only the embedding. The waste is
the pool size we configured. **Fix: `host-pool-mib: 0` at TP4**, which is keptn's own TP4 example
(`keptn/examples/hy4-flash-tp4.yaml:17`). At TP2, 24.5 GiB of experts need the pool. Keep 26000 there, or trim it to
about 25000, since the log shows ~0.9 GiB of headroom.

## 4. Recommendation (no plugin or stock edits)

| setting | TP2 pinned | TP4 pinned |
|---|---|---|
| today (ram, pool 26000) | 90.9 GiB | 96.1 GiB |
| `ngram-placement: disk=<LAB dir>` | ~30.7 | ~35.9 |
| plus `host-pool-mib: 0` (TP4 only) | ~30.7 | **~10.5** |

- **Optional extras:**
  - `--checkpoint-slots` below auto 112 cuts 68 MiB a slot at TP4, at some cost to the prefix cache;
  - `embedding-placement: vram` saves 2.8 GiB at TP4 but takes 0.7 GiB of KV per card.

  I would not change either yet.
- **Speed:**
  - `host-pool-mib: 0` at TP4 costs nothing, because the pool is empty today.
  - Disk is expected to cost a few % in decode (keptn: -3.6% warm) and **saves ~3 min per start**. The 16-seq cold
    figure is unknown.
- **GPU check (TP4, ~10 min, under the heavy lock):**
  - **Base config:** `tp4-m350-nospec.yaml` with `ngram-placement: disk=.../.cache/ngram` and `host-pool-mib: 0`.
  - **First start fills the file:** read SERVE and LAB temperatures before it.
  - **Startup log should read:**
    - "n-gram table (60.24 GiB) disk";
    - libr4d `hy4_host_embed_lookup_q` in the kernel selection;
    - "pinned by this process" ~10-11 GiB.
  - **Gate 1 greedy:** run the Gate 1 greedy probe against a `ram` baseline. It must match exactly.
  - **Throughput:** measure 1-seq and 16-seq decode tok/s against the gate's ram numbers.
  - **Repeats:** repeat the 16-seq run once warm.
  - **Loop:** run one loop case (`nospec-loop`).
  - **Logging:** keep `mem.log` running.
  - **If SERVE-direct is wanted instead:** try plain `disk` once. A refusal with "direct I/O" in the message means
    ntfs3 cannot do it.
- **Plugin change:** none needed.
