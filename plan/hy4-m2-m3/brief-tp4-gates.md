# Brief: tp4-gates (Opus) — TP4 versions of Gate 1 and Gate S

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/tp4-gates/` (scripts, `gpu-check.md`).
**No GPU, no servers, no commits.** CPU-only dry checks are fine.

## Why (Adam, 2026-12-03 11:38 AM)

"The real world use of hy4 is TP2 and TP4." Gate 1 (loop off = keptn plugin, controls-T=1 = T=2 λ=0, bit for bit)
and Gate S (speculation on vs off with the loop) were run only at TP2 on HIP 0+2 (plus one TP1 case). Pilot
collection now runs our build at **TP4** (HIP 0-3, buses 03 06 09 20; 881 tok/s at 16 clients). Every correctness
gate must also hold at TP4. Development and tests favor TP4 from now on when it fits.

## Task

1. Make TP4 driver copies (never edit the originals; `spec-check.sh` is running right now):
   - from `out/keptn-port/scripts/gate1-keptn.sh` (+ its verdict script): the Gate 1 checks at TP4.
   - from `out/loop-spec/scripts/spec-check.sh` (+ `spec-probe.py`, `verdict-spec.py`, YAMLs): the Gate S cases that
     matter at TP4 — stock spec on/off, loop off vs stock, controls-T=1 vs T=2 λ=0, T=2 and T=3 spec on vs off
     (short + long prompts, refeed), the sabotage controls. Skip the TP1 case and anything TP-independent you can
     justify skipping; say what you skipped and why.
   Keep each check's comparison identical to the TP2 version (references taken at TP4 against TP4: stock vs ours on
   the same TP, never across TP sizes, since batching/TP changes bits).
2. Card check: HIP 0,1,2,3 must map to buses 03 06 09 20 (torch), and the log's "rank N" serving lines must show all
   four. Never HIP 4. TP4 YAMLs: base on `out/m4-run/tp-test/tp4-s16-pin0.9.yaml` (fits; 27.5 GB per card) with the
   loop and speculation settings from the TP2 YAMLs; pin `num-speculative-tokens`.
3. One combined driver if practical (one lock hold, stops every server it starts, refuses beside a foreign server,
   holder note after locking), with a time estimate. Target ≤ 30 min (TP4 loads in ~40 s).
4. `gpu-check.md`: the exact command and pass conditions. Use `.home` / `.home-spec` / `.home-stock` as the TP2 runs did
   (the spec build is committed as keptn `b22049d`).

Report in the 10-line format.
