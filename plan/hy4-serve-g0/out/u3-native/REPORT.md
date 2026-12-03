# u3-native training: the decoder, the fit, local training, plan changes

u3-native, 2026-12-03. Desk only: no GPU, builds, servers or spending. I read the u3 container's header and
directory, and decoded about 60 MB of it on the CPU. *est.* marks an estimate.

## Verdict

**u3-native is feasible and a good idea. It costs about 6 agent-days of trainer work (range 5-8). Pilot cash
changes by about +$5 (one month of object storage for the upload) ± $1 of GPU time.**

- **We don't need to reverse-engineer a decoder.** Code000's engine already decodes every format in the container on
  the host, in one function: `enc_decode_rows` (`core/format/encoding.h:39`). Formats it doesn't decode itself go to
  libquant's `grid_tcq_decode` (`libquant/lq_grid.cpp:1196`, about 90 lines). That code is the specification and the
  bit-exact oracle. No Python decoder or exllamav3 copy exists anywhere local, and keptn's quantizer is gone upstream.
  None is needed.
- **The file is easy to read.** The `.rad` file holds the canonical row-major planes (the GPU's tile reorder happens
  at load), described by fixed C structs in `abi/rad_format.h` (184 lines). `rad-info --planes GLOB` already prints
  every plane's offset and size.
- **The decoder works.** I wrote a numpy decoder for all five formats Hy4 uses (`decode_probe.py`, 150 lines). It ran
  on real tensors of layer 11. Every trellis table it regenerated from its (A, B) pair equalled the stored
  65,536-entry table, and the values came out sane. It cannot prove the trellis row order, though: expert weights look
  Gaussian in either order. Bit-exactness needs a dump from the engine (below).
- **It fits with room to spare.** The packed u3 experts for layers 11-41 are 48.6 GB, against 112.3 GB in FP8. On one
  MI300X the step peaks at about 124 GB with 16k-token microbatches, or 144 GB at 24k. The FP8 plan was 150-165 GB.
- **Decoding is cheap if it is compiled.** With a Triton or `torch.compile` decode, unpacking adds 2-5% to step time
  (*est.*). In plain eager PyTorch it would add 60-200%. So eager is for tests only.
- **It removes risk the FP8 plan carried.** The pilot no longer needs the e4m3fn→fnuz conversion, the 287 GB
  download, or the untested FP8 load. It also removes the base-model mismatch: u3 vs bf16 is KL 0.038, top-1 94.5%
  (`plan/archive/hy4-loop-build/out/inputs/risks.md:19`). That is about 4x the pilot's abort threshold
  (`loop_gain_T2` > 0.01 nats), so training on FP8 could plausibly have erased the gain we want to measure.
- **New risks.**
  1. **The u3 file exists only on our disk.** The IQR-V4 files were purged upstream, so the cloud copy must be
     uploaded from home (138 GB), and our only copy sits on SERVE, the drive that dropped off the bus twice.
  2. **A small mismatch with serving remains.** Radiance multiplies u3 weights by rotated int8 activations
     (`i8a8h`, `docs/IQR.md:4-15`); the trainer uses bf16 activations. Parity checks must allow for that and must
     condition on Radiance's router and indexer choices.
  3. **The full debug-tap set doesn't fit at 2,048 rows.** It needs about a 12.4 GiB arena
     (`hyv4flash_common.h:651-655`), more than the cards have left after the weights. Parity rows must be short
     (about 256 tokens) or use the light tap.
- **Local training is feasible but slow**, and it would need its own pipeline code. It fits on 4 cards and is tight on
  3, at about 2-7 minutes per 32k-token step (*est.*). See section 3.

## Effort and cost

| Work item (trainer) | Agent-days |
|---|---|
| `.rad` reader in Python (header, directory, planes and encodings per `abi/rad_format.h`, mmap), cross-checked against `rad-info -v` | 0.5 |
| Five torch decoders plus the FWHT, eager reference (port of `lq_grid.cpp:1186-1286` and `encoding.cpp:200-330`) | 1.0 |
| Engine dump tool, out of tree: links `build/core/librad_core.a`, loads `quantizers/libquant.so`, calls `enc_decode_rows`, writes `.npy` golden fixtures (no engine source edits) | 0.5 |
| Loader rewrite (`hy4_weights.py`): rad names → trainer modules. Only renames, row splits and joins (`RAD_MAP_ROWS/CONCAT`, `map_copy/join`); q_b is split head-major into q_nope/q_rope (`hyv4flash_attn.h:238-257`); expert gate rows come first (`hyv4flash_moe.h:389`) | 1.0 |
| `U3Experts`: decode into a BF16 scratch per layer visit, prefetched on a side stream; grouped BF16 GEMM forward and backward (adapted from `fp8.py`'s `FrozenFP8GroupedMoEFn`); compiled or Triton decode | 1.5 |
| Layer-wise parity against Radiance u3 taps, run locally on one R9700 and conditioned on Radiance's routing and indexer choices | 1.0 |
| Cloud: stage u3 in object storage, the bootstrap pulls it and checks its sha256; drop the FP8 download and fnuz steps | 0.5 |
| **Total** | **~6 (5-8)** |

| Pilot cost line (150 steps, MI300X $2.59/h) | FP8 plan | u3-native |
|---|---|---|
| Weights to the droplet | 287 GB from HF, ~5-10 min | 138 GB from our object storage, ~3-5 min; **upload from home beforehand**, at no GPU cost |
| Storage | — | ~$5 for a month of DigitalOcean Spaces (250 GiB included) |
| Unpack overhead | dequant fused in the FP8 kernel | +2-5% of training time (*est.*, compiled), under $1 |
| fnuz conversion and FP8 load risk | present | gone |
| **Net** | $26-39 (plan.md M6) | **about +$5 ± $1**; +$3-10 more only if the decode stays eager |

## 1. A PyTorch decoder for u3

**What the container uses.** `rad-info -v` gives 43,657 entries (`rad-info-v.txt`, summary in `enc-inventory.txt`,
recipe in `recipe.txt`).

| Tensors (text layers 0-41) | On-disk encoding | Decode, per the engine | GiB |
|---|---|---|---|
| `ffn_gate_up_exps` (512 a layer, [3072 × 1536]) | `trellis`, u3 codes, L=16, `tcq_code=mad`, runs of 128 rows, f32 per-row scale, f32 per-128-column `scale.col`, `fwht128` | state_r = the last ⌈16/3⌉=6 codes of its column, code_r lowest, wrapping around within each 128-row run; v = int8 LUT[state] × (s_row × s_col[j/128]); then an unnormalized FWHT over each 128 columns | 36.08 |
| `ffn_down_exps` (512 a layer, [1536 × 1536]) | `affine`, u4 codes into a 16-entry f32 table (w4nl), E4M3 scale per 64 columns, f32 tensor scale, `fwht128` | table[code] × e4m3(s) × s2, then the FWHT | 23.78 |
| attn_q_a/q_nope/q_rope/gate, shared-expert gate_up, latent_in, layer 0's dense gate_up | `trellis`, u5, L=16, mad, runs of 128/256 rows | as for the u3 experts | 1.89 |
| attn_output, shared-expert down, latent_out, layer 0's dense down; `output.weight` (no FWHT) | `i8 × bf16` per 128 columns, `fwht128` | q × s, then the FWHT | 2.12 + 0.35 |
| Engram tables (layers 1, 11, 21, 31) | E4M3 rows × bf16 per-row scale | gathered rows only | 60.24 |
| Norms, kv_a/kv_b, router, indexer, hc, token_embd | plain bf16 / f32 | none | ~2.2 |

**Reference decoders found.**
- Engine host decoder (the oracle): `core/format/encoding.cpp` decodes plain and affine, tables included, under every
  transform. It says "the oracle, rad-convert's error measurement and re-quantisation all decode through this one
  implementation" (`encoding.h:4-6`). Trellis codes go to `grid_tcq_decode` (`lq_grid.cpp:1196-1286`), and
  `tcq_lut_mad` sits at `:1186`. The bit reader is `rad_load_bits` (`abi/rad_plugin.h:377`).
- Device decoders: `plugin/plugins/libr4d_hy4flash/r4d_iqr_dec.h` (472 lines) and `r4d_iqr.h`. These read the
  GPU's tile reorder, not the file, so they are not a port target.
- Absent: keptn's Python quantizer (renamed and purged upstream), exllamav3, and pip/uv caches. A `find` under
  `~/.cache`, `LAB/Projects` and `SERVE/Projects` found nothing. The plugin's `exl3_decode.c` handles EXL3, not
  IQR-V4.

**Port size.** Trellis is about 60 torch lines. The state can be computed in parallel as 6 rolled shifts per run, so
there is no sequential row loop. The mad LUT can be recomputed (multiply-add, mask, byte sum) or read from the stored
plane. Affine with its table is about 30 lines, i8 about 10, E4M3 rows about 15, the FWHT about 15. That makes about
150 lines eager (see `decode_probe.py` for the numpy version). A fused Triton kernel for the experts adds about 200
lines.

**Bit-exact check.** Use the engine as the oracle. A roughly 100-line out-of-tree tool opens the `.rad` with
`RadFile`, loads `libquant.so` (`enc_add_decoder`), and dumps `enc_decode_rows` output in f32 for chosen tensors and
row ranges. The torch decoder must match bitwise in f32: mirror the f32 operation order `lut × (s_row × s_col)`, then
the butterfly in `encoding.cpp:29` order. Building that tool needs the heavy-lane slot (one small target). The
engine's `RADIANCE_OP_ORACLE` (`scripts/oracle.sh`) already compares device kernels against this host decode.

**Speed-ups that keep it exact.** Each gate_up value is an exact int8 (-117..120 observed) times scales, so a BF16
decode before the FWHT is exact. Rotating the activations instead of the weights (x·Wᵀ = (H x)·W_rotᵀ blockwise,
H symmetric) removes the weight FWHT entirely. That is what Radiance's own int8 GEMMs do. It is optional, for M8.

**Container layout for the trainer.**
- The `RadFileHeader` sits at offset 0 (magic, version, section offsets). The string, metadata, directory,
  plane-table and encoding sections sit at the end of the file (offsets near 138.08 GB); the data blob starts at
  6 MiB.
- Each `RadFileEntry` carries a name offset, an index into the encoding table, a rank, a logical shape,
  `plane_first` and `n_planes`. Each `RadFilePlane` is (offset, bytes).
- Experts are addressed as `base + id × 3,072,000` per layer (`rad-info.txt`), with gate_up at +0 and down at
  +1,851,392.
- Plane order for a trellis tensor: codes, scale, trellis LUT, mad (A, B), scale.col. For example,
  `blk.11.ffn_gate_up_exps.0`: 1,769,472 / 12,288 / 65,536 / 8 / 48 bytes (`planes.txt`).
- The reader mmaps the file and slices planes with numpy at those offsets.

## 2. Fit and speed on one MI300X 192 GB (core 11-20, coda 21-41)

Byte counts come from `budget.txt`.

| Item | FP8 plan | u3-native (JIT decode) |
|---|---|---|
| Routed experts, layers 11-41 | 112.3 GB | **48.6 GB** packed |
| Non-routed, layers 11-41 | 9.2 GB bf16 (the current loader dequantizes to bf16) | 9.2 GB bf16, decoded once at load (4.4 GB packed) |
| Decode scratch (one layer's 512 experts in BF16, double-buffered) | 0 | 2 × 7.25 = 14.5 GB |
| Head f32, adapter + AdamW, CE chunks, slack | ~11 | ~11 |
| Activations + recompute + eager attention, 16k / 24k microbatch (`hy4-pytorch.md` §3) | 40.2 / 60.4 | 40.2 / 60.4 |
| Engram tables (layers 11/21/31) | host RAM (bf16, 95 GB) | host RAM (E4M3, 45 GiB) or precomputed lookups |
| **Total** | ~172 / 192 → microbatch limited to ~16k | **~124 / 144 GB**; 8k ≈ 104 GB |

- **Unpack cost.** One layer visit reads 1.57 GB of codes, writes 7.25 GB of BF16, and the GEMM then reads 7.25 GB
  where FP8 read 3.6 GB. That is about 12.5 GB of extra traffic plus 0.93 TFLOP for the FWHT, or **~5-7 ms per
  visit** compiled (*est.*, at ~4 TB/s achieved).
- **Visits per microbatch** at T∈{2,3}: pass 0 (10) + extra passes with grad (1.5 × 10 × 2) + teacher coda (21) +
  student coda with grad (21 × 2) ≈ 103. Grad layers decode twice: forward, then recompute and backward together.
- **Per microbatch** that is ≈ 0.6 s against the plan's ~12-25 s per 16k microbatch on an MI300X (`REPORT.md` §5.2
  at 10% MFU, 0.5-1.0× H200). **+2.5-5%.**
- **Eager PyTorch** (~12 full-tensor int32 passes, ~150-250 ms per visit) would take 15-26 s per microbatch, which
  doubles or triples the step. So tests only.
- **Unpacking only the experts a batch hits saves nothing in training.** A 2k-token row makes 32k (token, expert)
  pairs over 512 experts, so every expert is hit. It matters only for short evals.
- **Pilot projection.** 150 steps × 32k tokens: training time +3-18 min, under $1. Setup is slightly shorter (138 GB
  pulled instead of 287 GB, no fnuz conversion). Net about +$5 including object storage.

## 3. Local training on the R9700s (one paragraph)

**Feasible on 4 cards, tight on 3, slow either way.**
- **Memory.** Layers 11-41 packed are 48.6 GB of experts, plus 4.4 GB of non-routed weights (decoded just in time)
  and 1.1 GB for the head: 54 GB. Split three ways that is ~18 GB a card, plus decode scratch (1.8 GB if decoding in
  128-expert chunks), plus 2-4k-token rows (2.6-5 GB saved activations, 1-2 GB recompute, 1.6-3.2 GB eager attention)
  and context. That comes to ~26-31 GB of 32 per card: it fits, but tight. Four cards leave about 6 GB spare a card.
- **Host RAM.** It holds the three E4M3 Engram tables (45 GiB, mmapped) only while Radiance is stopped; Radiance peaks
  at 107.5 GiB of 121.
- **Speed (*est.*).** An R9700 has ~190 TF bf16 dense (spec, unverified) and ~640 GB/s, so a decode costs ~40 ms a
  visit. Layer pipelining with one row in flight keeps one card busy at a time. A 32k-token step (8 × 4k
  microbatches) comes to **~2-7 min**, so 150 steps is ~5-17 h (a night or two), and the 1,200-step M8 run is
  40-140 h, which is impractical.
- **What it would take.** A 3-4-stage pipeline split (+1-2 agent-days, code the MI300X path doesn't need), HIP 0 (the
  owner's gaming card) for a fourth card, and M3 first proving the trainer on gfx1201.
- **Recommendation.** Don't replace the rented pilot with this. Use one card locally for the layer-wise parity and
  decode tests, which need only one layer at a time: 7.25 GB BF16 experts + 0.3 GB, well within 32 GB.

## 4. What changes in the plan and code

**Code (`trainer/`).**
- New: `rad.py` (reader), `u3_decode.py` (decoders), `u3_experts.py` (autograd function), and a
  `tools/rad-decode-dump` built against the engine.
- `hy4_weights.py` gets a `load_hy4_rad()` beside `load_hy4()`; the module names come from the rad→HF map above.
- `fp8.py` stays for the FP8 fallback.
- The config gets `"base": {"container": "...u3.rad", "sha256": ...}` and drops `fp8_fnuz`.
- `hy4_reference.py` (parity against the PR text forward) becomes a structural check. The parity gate moves to
  Radiance taps.

**Plan.** M3 gains decoder tests and local layer-wise parity. M5 gains object storage and the upload, plus a backup of
the u3 file. M6 drops the FP8 download, and its parity target is Radiance u3. Details are in `plan-changes.md`.

**Data (M4).** Unchanged. The rows already come from u3, and the T=1 teacher is now the same model.

**Real risks.**
1. **The single copy of u3 is on SERVE**, which dropped off the bus twice. Back it up (BIG1) before M5.
2. **Upload time depends on the owner's uplink:** 138 GB takes ~3 h at 100 Mbit/s and ~20 min at 1 Gbit/s. Upload to
   object storage before renting, never to a billed GPU droplet.
3. **Residual train/serve mismatch from int8 activations in Radiance.** It is small compared with the weight
   mismatch, which this change removes. The engine's own host-vs-HF parity sees logits KL of about 2e-3
   (`docs/ARCHITECTURES.md:3594-3600`). Optionally, a fake-quant A8 in the trainer's forward (~50 lines) narrows it.
4. **Router and indexer near-ties flip between torch and Radiance.** Parity must substitute Radiance's choices, as
   the engine's harness does.
5. **The debug-tap arena** forces short parity rows (above).
6. **The adapter is tuned to u3's specific errors.** If it is ever served on u4 or another quant, its gain may
   shrink.

Gradients through 3-bit weights are not a concern: the base is frozen and only activation gradients flow.

## Files and commands

- `rad-info.txt`, `rad-info-v.txt`: `build/bin/rad-info [-v] u3.rad`, from the engine worktree `c9e9`. They read the
  header only.
- `recipe.txt`: `rad-info --recipe`.
- `enc-inventory.txt` (`enc_inventory.py`) and `budget.txt` (`budget.py`): parsed from `rad-info-v.txt`.
- `planes.txt`: `rad-info --planes` for 6 tensors.
- `decode_probe.py` → `decode-probe.log`: numpy decode of layer 11 (3 u3 experts, 1 w4nl down, q_a u5, attn_output
  i8) in 1.3 s. Every stored LUT equalled the regenerated `mad(A,B)`. Weight std was 0.022-0.026, all values finite,
  and int8-grid values ran -117..120.
- `structure_check.py` → `structure-check.log`: column-norm CV and kurtosis can't tell the trellis order apart (0.016
  vs 0.013, both kurtosis ≈ 3.1), hence the engine dump tool.
- Drive temperatures before the reads: Ubuntu 44°C, SERVE 41°C, Windows 42°C.
