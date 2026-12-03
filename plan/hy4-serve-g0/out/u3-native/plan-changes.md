# Proposed edits to plan.md for u3-native training (for the PM)

Evidence is in `REPORT.md` in this folder.

**Overview table**
- **M3:** "Trainer runs on ROCm with real weights; u3 decoder bit-exact; layer-wise parity with Radiance u3". Desk
  work grows by ~6 agent-days (5-8). GPU stays 2-4 h, plus ~1 h of parity on one R9700.
- **M5:** add "u3 backed up and staged in object storage". Cost ~$0.05 → ~$5 (a month of Spaces).
- **M6:** cost $26-39 → $31-45 (cap $50 unchanged). The $5 is storage; GPU time changes by under $1.

**M3. First real training**
- Add step 4. Build the u3 base path in `trainer/`:
  - a `.rad` reader;
  - torch decoders for the 5 formats (u3 and u5 trellis-mad, w4nl affine, i8 per-128, E4M3 Engram rows) plus the
    FWHT;
  - `load_hy4_rad()`;
  - `U3Experts`, with a compiled or Triton decode into a per-layer BF16 scratch.
- Add step 5. Build an out-of-tree `rad-decode-dump` against the M1 engine build (it links `librad_core.a` and
  `libquant.so`; no engine edits), which needs the heavy-lane slot. The torch decoders must match its
  `enc_decode_rows` output **bitwise in f32** for chosen tensors of every format.
- Add step 6. Run layer-wise parity on one R9700 against Radiance u3 debug taps:
  - rows of at most 256 tokens, because the full tap arena is ~12.4 GiB at 2,048 rows;
  - conditioned on Radiance's router and indexer choices;
  - tolerance set by the engine's own host-parity numbers;
  - report whether the int8 activations matter.
- **Exit adds:** decoder bit-exact; layer parity within tolerance; measured decode ms per layer visit on gfx1201.

**M5. Cloud ready**
- Add an owner step: create a DigitalOcean Spaces bucket and a scoped key, entered through a secure card.
- Add an agent step:
  - copy the u3 file to BIG1 as a backup (it was purged upstream; our SERVE copy is the only one);
  - upload u3 (138 GB, plus its sha256) to Spaces **before** any GPU rental;
  - the rehearsal pulls a 1 GB slice and checks its hash.

**M6. Hy4 pilot**
- Step 1: "download `tencent/Hy4-flash-FP8` (287 GB)" → "pull the u3 container from our bucket (138 GB) and check
  its sha256". Drop the fnuz conversion.
- Step 2: "memory fit (~112 GB est.)" → "~104 / 124 / 144 GB at 8k / 16k / 24k microbatches"; pick 16k.
- Step 2: "one-row parity against Tencent's model code" → "one-row parity against the Radiance u3 tap and logit dumps
  made locally in M3 (shipped with the run), conditioned on Radiance's decisions; plus decode ms per visit under 10%
  of step time, else stop".
- **Stop rule:** the unchanged 200 tok/s floor already catches an eager-speed decode.

**M7.** No change. It gets easier: the trainer and the server now share one base.

**M8.** Note: if the decode overhead measured in M6 is over 5%, do the optional exact speed-up first. It rotates the
activations instead of the weights and fuses the decode into the grouped GEMM (~1 agent-day).

**Risks table**
- Replace row "Hy4 does not fit or runs slowly on MI300X" with: "u3 decode slow on MI300X | M6 pre-flight |
  compiled or Triton decode; fallback: the FP8 path (`fp8.py`) kept as-is".
- Add: "Only copy of u3 is local (purged upstream; SERVE drive history) | M5 | BIG1 backup + Spaces copy".
- Add: "Home uplink too slow for 138 GB | M5 | upload overnight to Spaces; never while a GPU bills".
- Downgrade REPORT risk 9, "Train/serve mismatch (FP8 vs u3)": the weight mismatch is gone, and the int8-activation
  residual is measured in M3.

**Open decision for the owner:** a local 150-step run on 3-4 R9700s is possible (~5-17 h, +1-2 agent-days of pipeline
code, needs HIP 0) but is not recommended over the rented pilot.
