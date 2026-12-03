# m-series vs u3, serving side (mseries-serve, 2026-12-03)

## Verdict (plain language)

- **On the serving side, the m-series is a drop-in for u3.** Our fork build with the loop (de153052) loads m350, m410
  and m450 with the same TP2 config we used for u3. Only one change is needed: add `exl3i` to the `kernels:` line.
  Answers are correct, and Gate 1 (b) passes on m350 bit for bit: controls T=1 = T=2 λ=0 on 4/4 greedy and 5/5 traces,
  and the loop line shows in `/graph`. Host RAM peak (~107 GiB) and VRAM use are the same as u3's.
- **The cost is speed.** At one client with no speculation, m350 runs at 55.9 tok/s against u3's 69.8 (-20%). With
  the loop at T=2, m350 runs at 43.9 against u3's 56.4. The loop costs the same share on both (about -20% at T=2).
  Code000's own README shows the same gap with DFly2 on (u3 116-125 vs m350 84-95 tok/s at c1).
- **The gain is quality and a living upstream.** keptn's harness is the only same-setup comparison. On it, m350 has
  KL 0.0128 against u3's 0.0178 (-28%) at the same size (129.5 vs 128.6 GiB), and m410 has 0.0073. The m-series is
  downloadable and maintained. u3 has been purged upstream, so our SERVE copy is the only one.
- **Path A becomes usable.** keptn's plugin, which path A is written on, serves only EXL3 experts. It refused u3, but
  its changelog verifies it on m350. Switching turns path A (stock 2.4.1 + plugin) from dead into a real second
  serving route.
- **Recommended tier for the 2-card lane: m350.** It is the same size and expert footprint as u3, the fastest m-tier,
  and better than u3 on KL. m410 is the step up if quality matters more than ~10% speed: it loads, fits and answers
  correctly on TP2 too. m450 also fits but is slowest. The loop itself adds no meaningful memory on any tier.
- **Caveat:** we have not measured KL ourselves (no reference logits on disk). Every quality number here is keptn's.

## 1. Which engines serve it?

**(a) Our fork, de153052 (c9e93c74 + loop): yes, all three tiers tried.**
- Source: c9e93c74 carries EXL3-V3 support. `4dad28b7` (2026-12-01) "arch: add EXL3-V3 dense/MLP/MoE support to
  arch/common and hyv4flash" and `81f2759e` "exl3i: integrate EXL3-V3 RDNA4 kernel plugin, exl3import decoder"
  are both in `855f2b6b..c9e93c74`, followed by 9 exl3i perf/fix commits through 2026-12-02. `plugin/exl3i/` uses
  the `mad` codebook (`exl3i.h:11`, "codebook mad"). `build/radiance_home/kernels/exl3i.so` is built.
- The loop port already touches the EXL3 path. de153052 includes the "EXL3i reuse shared_up fix"
  (`rad_block_moe_fp8.h`, test `tests/exl3_arch_test.cpp:214`; RECHECK S3). That fix only matters for the m-series.
- First try: refused in 2 s with `no loaded kernel plugin declares op 'moe_exl3_gate_up'` / `'moe_exl3_down'`
  (`runs-try0/`). Fix: `kernels: libr4d_hy4flash,libavx,exl3i`. Code000's README says the same ("add exl3i for EXL3-V3
  containers"). After that: m350, m410 and m450 were each READY on try 1 in 28-30 s, with 0 `E` lines.

**(b) Stock 2.4.1 + keptn's plugin.**
- The card names `exl3-2.4.1-r1`. Our `plugin/` vendors r3.1 (`09d77fc`, `plugin/UPSTREAM.md:4`). **They are not the
  same build.** r3.1 is three releases later: r1 2026-12-01, r2, r3, r3.1 2026-12-02, then r3.2 2026-12-03 per
  Codeberg. Every `.so` hash differs between the two packages on disk, and r3.1 adds `ricursive_exl3` +
  `libr4d_ricursive`.
- Both serve the m-series. The r3.1 changelog has "Live 2x R9700 parity on hy4-flash-exl3-v3-m350.rad (stock
  v2.4.1)", and r2 has "m350 TP2: 107.5 tok/s combined".
- On disk already:
  - stock binary `LAB/Projects/Radiance/build/bin/radiance` (tag `v2.4.1`);
  - an r1 home `LAB/Projects/radiance-exl3-oot/home`, with package and tarball in `pkg/` and `dl/`;
  - the r3.1 package `hy4-loop-adapter/.worktrees/m1/.cache/g0/pkg/…r3.1…` with merged home `.cache/g0/home`.
- Prior runs on stock+r1 (2026-12-01, `radiance-exl3-oot/runs/`, DFly2 on):
  - m300 READY in 25 s, c1 112 tok/s;
  - m350 tune t01-t04, c1 98-103 tok/s (`m350-tune/results.tsv`).
  - One m350 start with `tp-wire: wht6` logged "ready" and then "not loaded: it stopped before it served"
    (`runs/20261201-1932/m350.server.try1.log`). The cause was not found; the tune runs without `tp-wire` started fine.
- Not re-run here: the fork worked, so the brief's fallback wasn't needed.

**(c) Path A on the m-series: yes; this is the model it was written for.**
- Path A (`b279a48..2178b49`) hooks `plugin/common/exl3_arch/rad_block_moe_q_exl3.h` and
  `plugins/hyv4flash_exl3/` (15 files, +1,183).
- That plugin's MoE reads EXL3 experts only, which is why it refused u3's IQR gate_up (stage2-summary). Its trunk
  readers cover the m-series trunk: u5 trellis / i8 (`hyv4flash.cpp:32-34`).
- So no design change is needed. Path A is still unbuilt and needs its own build + Gate 1.
- Vendored r3.1 is one release behind r3.2. r3.2's note: "Hy4-flash X-07 i8 latent KV on stock ABI 46".

## 2. GPU smoke (fork de153052, TP2 HIP 0+2, same YAML as u3 Gate 1 + exl3i)

07:00-07:03 CT under `heavy.lock`, 6 starts, all READY on try 1, 0 failures, every server stopped. Drives peaked at
51°C (SERVE). Lock released 07:03:18.

| Case | tok/s c1 256 | tok/s 128 | Peak RSS GiB | VRAM MiB (max of 2) | `/graph` loop note |
|---|---:|---:|---:|---:|---|
| u3 stock (Gate 1, for reference) | 69.8 | 70.2 | 107.6 | ≤32,507 | none |
| u3 T=2 λ=0 (Gate 1) | 56.4 | 56.4 | ~108 | ≤32,507 | yes |
| **m350 stock** | **55.9** | 55.2 | 107.3 | 32,491 | none |
| m350 controls T=1 | 53.8 | 52.3 | 106.1 | 32,491 | none (as u3) |
| **m350 T=2 λ=0** | **43.9** | 43.9 | 107.2 | 32,479 | `Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor` |
| m410 stock | 50.3 | 43.5 | 107.5 | 32,493 | none |
| m450 stock | 45.8 | 44.5 | 107.2 | 32,481 | none |

- **Gate 1 (b) on m350: PASS.** Controls T=1 vs T=2 λ=0: greedy 4/4 sha256, G0 traces 5/5 (text, tokens, logprob
  bits, finish, count). Controls vs stock: greedy 4/4, traces 0/5. That is the same pattern as u3: the controls graph
  changes logprob bits, not text.
- **Answer sanity.** Every tier answers the 5 G0 prompts correctly: 391, 9 beads, "Le train arrive à midi.", the
  function, "same". The 4 Code000 greedy prompts are coherent and match u3's in substance (LRU cache, O(n) rewrite,
  the two bugs, truncated snippet). The text differs from u3, as expected for a different quant.
- **Memory.** RSS is the same on every tier because it is set by config: 60.24 GiB n-gram table in RAM + 39,000 MiB
  host pool. That leaves ~6 GiB free, the same as u3. The cards are filled by design (elastic pool).
- **Expert VRAM share of the elastic pool:** m350 18.1 GiB a card, m410 17.8, m450 21.0. The m450 expert set
  (78.2 GiB) still fits VRAM + host pool, so nothing streams from disk.
- The 128-token figure for m410 (43.5) is below its 256-token c1 (50.3). One sample each; treat ±5 tok/s as noise.
- **Not measured:** T=3, more than one client, DFly2. The loop refuses speculation, so the loop's figures are no-spec.

## 3. Quality: reconciling 0.0178 vs 0.0384

- **Same data in both.** `hy4-flash-iqr-v4/kl-stats.md` (dated 2026-11-24) and the m-series card (2026-12-01) both
  use 160 prompts, 40,443 scored positions, reference PPL 1.9761 and an HF bf16 model at fp32. It is the same
  reference set.
- **What differs.** kl-stats: TP4, `max-num-batched-tokens` 4096, engine/plugin build of ≤11-24, no eps stated.
  Card: TP2, a build of 12-01, and "matched f32 Engram RMSNorm eps = 1.19e-7 … matching … current RadianceHy4Flash".
- The fork made f32 eps its default on 2026-11-21 (`cd7002f0`, DECISIONS U1). It is not on disk which engine keptn
  used for kl-stats. The most likely cause of the 2x gap is an eps mismatch and/or kernel fixes between 11-24 and
  12-01 (*est.*). TP2 vs TP4 alone should not double the KL (*est.*).
- **Apples to apples:** the card's own table, where u3 (0.01777, top-1 96.37%, PPL x1.0049) was re-measured in the
  same harness as the m-series. Do not compare 0.0384 with the m-series numbers. Use 0.0384 only as u3's historical
  figure.

| File | Total GiB | Expert GiB | KL mean | Top-1 | PPL x | Fork c1 tok/s (T=1, no spec) | T=2 λ=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| u3 | 128.6 | 60.0 | 0.0178 | 96.37% | 1.0049 | 69.8 | 56.4 |
| m300 | 120.9 | 52.3 | 0.0239 | 95.60% | 1.0071 | not run (*est.* ≥56) | — |
| **m350** | 129.5 | 60.9 | **0.0128** | 96.67% | 1.0050 | **55.9** | **43.9** |
| m410 | 139.9 | 71.3 | 0.0073 | 97.55% | 1.0020 | 50.3 | *est.* ~40 |
| m450 | 146.8 | 78.2 | 0.0059 | 97.86% | 1.0020 | 45.8 | *est.* ~37 |

**Ranking:**
- KL / top-1: m450 > m410 > m350 > u3 > m300.
- Size: m300 < u3 ≈ m350 < m410 < m450.
- Speed: u3 > m350 > m410 > m450.

m300 is worse than u3 on KL, so it is no successor. m350 is the like-for-like replacement. m410 has the best score
on keptn's metric.

## 4. Durability

- **keptn's plugin (Codeberg `keptn42/radiance-exl3-oot`):** Apache-2.0, 137 commits, last commit 2026-12-03 10:40
  +01:00, 5 releases in 3 days (r1 → r3.2), 7 open issues, 1 star, a single maintainer. EXL3 is its stated focus
  ("Why EXL3 (mad) First?"), so it is unlikely to drop EXL3 (*est.*). The risk is churn: each release changes
  binaries/schemas (r3.1 fixed stock-schema mismatches), so path A must pin a tag.
- **keptn's HF repo:** commit `26159c2` (2026-12-01) "Publish EXL3-V3 model card + recipes and purge superseded IQR-V4
  files". Card v1.2 (2026-12-02); our local README is v1.1. The m-series is re-downloadable; u3 is not.
- **Code000's fork:** Apache-2.0, 2,172 commits. `db56b958` (2026-12-02 08:31) "remove IQR kernels … (superseded by
  EXL3)" was reverted 49 min later (`debe11ce`). origin/main README still lists both formats. Only 4 commits since
  c9e93c74, none touching quant support. The direction is EXL3: 33 of 55 commits in `855f2b6b..c9e93c74` are
  by the "Antigravity EXL3" (14) and "Antigravity Perf" (19) authors. **So IQR is the format at risk in the fork, not EXL3** (*est.*).
- Note: the m-series trunk is still IQR-family u5 trellis / i8. Switching removes the IQR dependence only for routed
  experts.
- **Stock radiance 2.4.1:** it serves neither format natively; both come from plugins. The Codeberg releases page
  returned 404 to our fetch, so it is unknown whether anything newer than v2.4.1 exists.
- **Licences:** the model is Tencent Hy License 1.0 for both u3 and the m-series (same base, `LICENSE`/`NOTICE` in the
  repo). The engine fork and plugin are Apache-2.0. Switching changes no licence terms.
- **Training-side note (serving facts only):** the fork has a plain-C99 reference decoder for `mad` weights
  (`plugin/exl3_common/exl3import/common/exl3i_decode.{h,c}`, 169 lines, "THE ORACLE"). An m-native trainer would
  still need the u5/i8 trunk decoders as well.

## Files

- `runs/summary.json`: all fingerprints and numbers. `runs/<case>/`: server.log, code000-probe.json, p1-*.json,
  throughput-1.json, memory.txt, loopnote.txt, graph.json.gz.
- `runs-try0/`: the first try, without exl3i (refusal logs).
- `scripts/smoke.sh`, `scripts/compare.py`, `scripts/fork-tp2-nospec-m{350,410,450}.yaml`. The YAMLs are the u3 Gate 1
  YAML with the model path changed and `exl3i` added.
- `smoke.log`, `smoke2.log`.
