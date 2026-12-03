# Plan impact of training (and serving) on m350 instead of u3, milestone by milestone

From the trainer side. Serving facts are mseries-serve's. Δ is against `plan.md` as of `e6b19d3`. *est.* marks
estimates. Evidence is in `REPORT.md`.

**Thrown away overall:**
- u3-only decode research (the w4nl affine decoder and the u3-rate expert path);
- the Spaces staging plan;
- possibly the fork port, if path A takes over serving.

**No trainer code, M2 runs or M4 data are lost**, because none exist yet.

| Milestone | What changes | Thrown away | Easier | Δ days | Δ $ |
|---|---|---|---|---|---|
| **M1** Hy4 serves here | Gate 1 re-run on m350: λ=0 exactness, speed, host RAM. Route A: the fork `c9e93c74` serves m350 (it has `exl3i` in `hyv4flash_moe.h`), and the port `de153052` is kept. Route B: only stock 2.4.1 + keptn's r3.1 serves it, so our `plugin/` (path A, r3.1 + loop, unbuilt) becomes the main route | Route A: nothing. Route B: the fork port becomes the u3 fallback, unused | Route B is stock + plugin again: less fork drift; r3's `ngram-placement: disk` gives −59 GiB host RAM (keptn's figure) | A: +~1 h GPU. B: +0.5-1.5 agent-days + ~1 h heavy lane (*est.*) | 0 |
| **M2** Untrained loop test | Runs on m350. Also record the core layers' rates: L11-15 gate_up at 2.5 bits (u3: 3.0) | — | — | 0 | 0 |
| **M3** First real training | Base path = trunk (unchanged from the u3 plan) + `exl3i` experts. Step 5's bit-exact check: experts done now against keptn's C oracle (`exl3i_dump.c`); the trunk still uses the `enc_decode_rows` dump. Parity is against m350 taps on the M1 engine | u3 w4nl and u3-rate expert decoders (not written yet) | The expert decoder is written and bit-exact. The u3 trellis order is settled by the cross-check (useful for u5 trunk confidence) | **−0.5 to −1 agent-day** (~5.5 vs ~6) | 0 |
| **M4** Pilot data | The answers come from Radiance on m350 (the T=1 teacher = the served tier) | — | — | 0 (speed per mseries-serve) | 0 |
| **M5** Cloud ready | No Spaces bucket, no scoped key, no 138 GB upload. The rehearsal pulls a 1 GB range from HF at the pinned revision and checks it | The Spaces staging plan and the upload | One fewer owner secret. The "only copy" question goes away for training | −77 min upload; −1 owner step | **−~$5** |
| **M6** Hy4 pilot | Pull m350 from HF (`--revision 39c05295…`, sha256 `c4761bd3…`), 139 GB, ~3-12 min (*est.*). Memory ~128 GB at 16k (*est.*). Decode +3-7% of step time (*est.*) | — | No dependency on our uplink or the SERVE drive | 0 | ±$1 (cap $50 unchanged; $26-40 instead of $31-45) |
| **M7** Serve the adapter | Path B is built on whichever M1 route serves m350. If route B: on top of `plugin/` (r3.1) rather than the fork | If route B: nothing desk-side; the path B code targets `hyv4flash` either way (*est.*) | Same base for trainer and server. Free extra eval: the m350 adapter on m410 | 0 | 0 |
| **M8** Full run | Unchanged. The exact speed-up (rotate activations by suh/H and svh/H, decode Ŵ by lookup table only) is exllamav3's native form here | — | The speed-up is simpler than for u3 | 0 | 0 |
| **M9** RL stage | Unchanged | — | — | 0 | 0 |
| **M10** Verdict | Durability: re-check our edits against keptn's next plugin tag (route B) or Code000's next commit (route A) | — | Route B: the rebase target is a versioned public bundle | 0 | 0 |
| **Net** | | | | **Route A: about −0.5 to −1 day. Route B: about −0.5 to +1 day** | **about −$5** |

**Upload and staging.**
- None if HF keeps the files.
- Fallback from SERVE: m350 139.1 GB or m410 150.2 GB, 77 or 83 min at 30 MB/s. u3 is 138.1 GB, or 77 min.

**HF repo** (API, 2026-12-03): public, `gated: false`, revision `39c05295bc8c…`. The LFS sha256 of all four files
equals our manifests.
