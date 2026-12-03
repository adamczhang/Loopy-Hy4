# Training on the EXL3-V3 m-series instead of u3: decoder, fit, plan impact, risks

mseries-train, 2026-12-03. Desk only: no GPU, builds of the engine, or servers. I read the m-series headers with
`rad-info` and decoded about 10 MB of m350 on the CPU. I also compiled keptn's two-file C decoder. *est.* marks an
estimate; everything else has a source.

## Verdict

**Switching training to the m-series makes the trainer side somewhat easier and slightly cheaper. It changes nothing
for the worse that I can find on this side. Train on m350 and serve m350.**

- **The expert decoder is already done and bit-exact.** My numpy decoder for the m350 routed experts matched keptn's
  C reference bit for bit, both before and after the rotations, on 3 tensors at 2.5 and 3.5 bits
  (`oracle-compare.log`). For u3 that proof still needed an engine-linked dump tool (0.5 agent-day, heavy lane). Here
  the reference is two plain C files that compile in a second.
- **The trunk is u3's trunk, byte for byte.** All 1,674 non-expert tensors have the same encoding, shape and size in
  u3 and m350. The 68 tensors I hashed (layers 11 and 30, plus the output head) are byte-identical
  (`trunk-compare.log`). All four tiers use the same trunk recipe. So the u3 work on the reader, the trunk decoders and
  the loader carries over unchanged.
- **Trainer effort is about 5.5 agent-days (4.5-7), against about 6 (5-8) for u3.** That saves roughly half a day to
  a day. None of the u3 *code* is lost, because none has been written yet (`trainer/src` has no `.rad` code). About
  80% of the u3 *research* still applies.
- **No upload and no bucket.** keptn's Hugging Face repo is public and not gated. Its file hashes equal our copies'
  (`hf-repo-check.txt`), so the cloud machine can download straight from Hugging Face. That removes the 138 GB
  upload, the Spaces bucket, its scoped key, and about $5.
- **It fits on one MI300X.** m350's experts for layers 11-41 are 52.1 GB, against u3's 48.6 GB, so the step peaks at
  about 128 GB at 16k-token microbatches. m410 peaks at about 137 GB (*est.*, from the u3 budget plus the byte
  difference). Decode cost is about the same as u3 (*est.* +3-7% of step time compiled).
- **The main new risks are not on the trainer side.** They are:
  1. Which engine serves m350 with our loop. That is mseries-serve's question. Gate 1 has to be repeated on m350.
  2. m350 stores loop-core layers 11-15 at 2.5 bits for gate_up, below u3's 3.0. Its overall KL is still lower than
     u3's.
  3. keptn has purged a repo before, so the run should pin the revision.
- **Training on one tier and serving another is not recommended.** The trunk is shared, but the difference between
  tiers is probably about the size of the gain we are trying to measure (*est.*). Checking an m350-trained adapter
  on m410 costs nothing, because evaluation runs locally.

## 1. A PyTorch decoder for EXL3-V3 `mad` routed experts

**What it is: exllamav3's trellis layout with keptn's own codebook.**
- **The parts that match exllamav3 (MIT):**
  - 16×16 tiles, each 16·K bits, stored as one MSB-first bit ring and read through a 16-bit sliding window;
  - exllamav3's `tensor_core_perm` tile order;
  - half-integer rates that alternate KA and KA+1 bits (mask 0xAAAA). exllamav3's `quantize.py` has this as
    `frac_k`, per the web lookup;
  - W = diag(svh)·H·Ŵ·H·diag(suh), with 128-point Hadamards on both sides and f16 `suh`/`svh` vectors.
  - Sources: `plugin/common/exl3import/common/exl3i_decode.h:1-20`, `exl3_decode.c:40-51`, and
    `include/exl3i_encoding.h:1-35`. The header itself says "Integer K is exllamav3's own trellis exactly".
- **What is keptn's own:**
  - The codebook `mad`: q = bytesum(((state·0xD0474B + 0x2545F491) mod 2³²) & 0x3F3F3F3F) − 126, and value =
    fp16(q · 4 · fp16(0x1EEE)) (`exl3i_decode.c:19-23,32-39`).
  - exllamav3's own codebooks are 3INST, MCG and MUL1. MUL1 is the closest: a multiply, a byte sum and the same
    0x1EEE constant, but no addend and a different multiplier and offset (web lookup of `codebook.cuh`).
  - `mad` is the same hash family as u3's IQR trellis. u3 uses A = 0xB5297B with the same B
    (`u3-native/decode-probe.log`).
  - keptn also allows any rate in steps of 1/8 (m/16, m even) and gives sub-1-bit steps a salt. The m-series files use
    only K ∈ {2, 2.5, 3, 3.5, 4, 4.5, 5, 6}, one rate per layer and kind for all 512 experts (`budget-mseries.txt`).
- **No outside Python reference exists for `mad`.** exllamav3 has no `mad` codebook. Its Python file has
  `tensor_core_perm` and `frac_k`, but the agent found no torch decode function. That doesn't matter, because keptn's
  C reference is in our tree.

**The trunk formats match u3's exactly.**
- Recipes: the only lines that differ between u3 and m350 are the two expert lines (`recipe-m350.txt`).
- Trunk tensors: listed in the first verdict section (`trunk-compare.log`).
- So the trunk decoders planned for u3 cover the m-series: u5 trellis-mad, i8 × bf16/128 with FWHT, E4M3 Engram rows,
  and plain bf16/f32. The u3-only w4nl affine decoder drops out. The u3 trellis decoder stays, as the u5 trunk decoder.

**Inventory of m350** (`rad-info-m350.txt`, `rad-info-v-m350.txt`, `enc-inventory-m350.txt`, `budget-mseries.txt`).

| Tensors | Encoding | GiB |
|---|---|---|
| `ffn_gate_up_exps` (41 layers × 512, [3072 × 1536]) | `exl3i`: planes codes (a 1-bit placeholder), record u32 [rows/16 × (cols/16)·m/2], suh f16 [1536], svh f16 [3072], suh.1 f16 [1536] (the up half); transform `mad/h128/k<rate>` | 38.6 |
| `ffn_down_exps` (41 × 512, [1536 × 1536]) | `exl3i` with planes codes, record, suh, svh | 22.3 |
| Trunk, Engram, vision, DFly2 drafter | identical to u3 (see above) | 68.6 |
| **Total file** | RAD2, 43,657 entries (as in u3) | 129.54 |

Experts by tier:

| Tier | All layers | Layers 11-41 | Core 11-20 | Core gate_up / down rates |
|---|---|---|---|---|
| m300 | 52.3 GiB | 44.4 GB | 11.9 GB | 2-2.5 / 3-3.5 |
| m350 | 61.0 GiB | 52.1 GB | 14.5 GB | 2.5 (L11-15), 3.5 (L16-20) / 3.5 |
| m410 | 71.3 GiB | 61.2 GB | 18.2 GB | 3.5-4 / 4.5 |
| m450 | 78.3 GiB | 66.5 GB | 20.3 GB | 4-4.5 / 4.5-5 |
| u3 (for reference) | 60.0 GiB | 48.6 GB | 15.7 GB | 3.0 / w4nl 4-bit |

These match the model card's 52.3, 60.9, 71.3 and 78.2 GiB. Per-layer rates are in `budget-mseries.txt`.

**The decode probe** (`decode_probe_m350.py` → `decode-probe-m350.log`) is a numpy decoder of about 90 lines. It ran
on blk.11 gate_up expert 0 (K = 2.5), blk.11 down expert 0 (K = 3.5) and blk.30 gate_up expert 5 (K = 3.5), taking
0.06-0.16 s per tensor.
- Weight std was 0.021-0.023, all values finite, and int8-grid q ran −122..121.
- **Bit-exact check:** `exl3i_dump.c` is an out-of-tree harness. It links only `exl3i_decode.c` and `exl3_decode.c`,
  built with `gcc -ffp-contract=off`. Its `exl3i_decode_rows` and `exl3i_decode_what_rows` outputs equal numpy's
  byte for byte on all 3 tensors (`cmp`, `oracle-compare.log`).
- **Cross-check against u3** (`xcheck_u3_m350.py` → `xcheck-u3-m350.log`): the same expert decoded from both
  containers.

| Comparison | Correlation | Relative difference |
|---|---|---|
| gate_up, u3 decoded in the probe's row order vs m350 | 0.958 | 0.29 |
| gate_up, u3 decoded in the reversed order vs m350 | 0.003 | — |
| down | 0.987 | — |
| A mismatched pair (control) | 0.000 | — |

- **A bonus for u3: this settles the trellis row order that `u3-native/REPORT.md` could not prove.** The order in
  `u3-native/decode_probe.py` is the right one.

**Is there a bit-exact reference in the engine? Yes, two copies.**
- keptn's oracle `exl3i_decode.h/.c` ("THE ORACLE … every exl3i decoder is checked against this file") is in
  `plugin/common/exl3import/common/` (r3.1, Apache-2.0).
- The same headers are in Code000's fork at `engine/.worktrees/c9e9/plugin/exl3_common/exl3import/common/`; only
  `exl3i_moe_abi.h` differs between the two copies.
- The device kernels (`plugin/exl3i/*.hip`) are tested against this oracle.
- The trunk formats still need the engine's `enc_decode_rows` dump for their bitwise check, as for u3.

## 2. Effort and fit compared with u3

| Trainer work item | u3 (agent-days) | m-series (agent-days) | Why |
|---|---|---|---|
| `.rad` reader | 0.5 | 0.5 | Same RAD2 container and structs |
| Torch decoders (eager reference) | 1.0 (5 formats) | 0.75 | Trunk decoders unchanged; w4nl dropped; the `exl3i` numpy decoder is written and bit-exact, so only a torch port remains |
| Bit-exact dump tools | 0.5 (engine-linked, heavy lane) | 0.4 | Experts done (`exl3i_dump.c`, no engine link); the trunk still needs the `enc_decode_rows` dump |
| Loader (`load_hy4_rad`) | 1.0 | 1.0 | Same tensor names and trunk |
| Expert autograd function + compiled/Triton decode | 1.5 | 1.5 | One rate per layer, and the state comes from a fixed-offset gather (no rolled shifts), but the Hadamard is on both sides (or rotate activations, see below) |
| Layer parity against Radiance taps | 1.0 | 1.0 | Both stacks have `RADIANCE_HY4_TAPS` (`plugin/plugins/hyv4flash_exl3/hyv4flash_common.h:588`). Needs an engine that serves m350 with taps |
| Cloud staging | 0.5 | 0.25 | `hf download` pinned to revision `39c05295…` plus a sha256 check; no bucket |
| **Total** | **~6 (5-8)** | **~5.5 (4.5-7)** | |

**Fit on one MI300X 192 GB** (u3's budget from `u3-native/REPORT.md` §2, plus the expert-byte difference; *est.*):

| Tier | Experts 11-41 | Δ vs u3 | Peak at 16k microbatch | Peak at 24k |
|---|---|---|---|---|
| u3 | 48.6 GB | — | ~124 GB | ~144 GB |
| m350 | 52.1 GB | +3.5 | ~128 GB | ~148 GB |
| m410 | 61.2 GB | +12.6 | ~137 GB | ~157 GB |
| m450 | 66.5 GB | +17.9 | ~142 GB | ~162 GB |

- All tiers fit at 16k with room to spare. The decode scratch is unchanged: one layer's 512 experts in BF16 is
  7.25 GB, double-buffered.

**Decode cost (*est.*).**
- **Traffic per layer visit.** Codes read: m350 1.68 GB and m410 1.97 GB, against u3's 1.57 GB. The same 7.25 GB of
  BF16 is written either way.
- **The Hadamard runs on both sides**, about 1.9 TFLOP per visit as a matmul against u3's 0.93. That makes **~6-9 ms
  per visit** compiled, against ~5-7 for u3, or **+3-7% of step time**.
- **Eager PyTorch** costs about the same as for u3, so it is for tests only.
- **The exact speed-up is more natural here.** W = diag(svh)·H·Ŵ·H·diag(suh), so you can apply diag(suh) and H to the
  input and H and diag(svh) to the output, and multiply by Ŵ, which holds only q (an exact integer in bf16) times one
  constant. Then the weight decode is just a lookup table (and could stay int8, which halves the scratch). That is
  exllamav3's own design. M8 option, ~1 agent-day.

**Reusable kernels on ROCm: none that drop in. Reuse the reference math instead.**
- exllamav3's kernels are CUDA (MIT). They are inference GEMV/GEMM only: no backward pass, no MoE training, and no
  `mad` codebook. exllamav3 has `USE_ROCM` fallbacks in `codebook.cuh`, and several community ROCm forks exist
  (unverified). It also has Triton kernels, but for attention and cache, not weights.
- keptn's `plugin/exl3i/*.hip` and the fork's `plugin/exl3i/*.hip` are gfx1201 (RDNA4, wave32) inference kernels and
  do not port to MI300X (gfx942).
- So the plan stays as for u3: a Triton decode, portable to gfx942 and gfx1201, written from `exl3i_decode.c` and the
  numpy probe. That is about 200 lines (*est.*).

## 3. Plan impact, milestone by milestone

The table is in `plan-impact.md`. In short:

**Thrown away:**
- the u3-specific expert decoding (w4nl affine; the u3-rate expert path);
- the Spaces staging plan;
- u3's memory numbers, re-derived above.

**Kept:**
- the reader, trunk decoders, loader map, parity method and fit method;
- the bit-exact-dump idea, now done for experts.

**What happens to the fork port (`de153052`) depends on mseries-serve.**
- If Code000's fork at `c9e93c74` serves m350 (it has `exl3i` in `arch/hyv4flash/hyv4flash_moe.h`), the port is kept
  and Gate 1 is re-run on m350 (~1 h GPU).
- If only stock 2.4.1 + keptn's plugin serves it, path A becomes the main route. That is our `plugin/`, which is
  exactly the r3.1 bundle the model card was tested on: r3.1 is newer than the card's r1 (`plugin/UPSTREAM.md:4`,
  `CHANGELOG.md:9-60`). It needs its first build and Gate 1 (*est.* 0.5-1.5 agent-days plus ~1 h heavy lane). The
  fork port then becomes the fallback for u3.

**What becomes easier:**
- M5 loses the bucket, key, upload and backup question;
- M3's expert oracle is done;
- the serving stack may be stock + plugin again, with less fork-drift risk;
- r3's `ngram-placement: disk` cuts host RAM by 59 GiB on stock, per keptn (`plugin/CHANGELOG.md`, r3 Performance).

**Days and dollars against the current plan:**
- trainer about −0.5 to −1 agent-day;
- Gate 1 re-run: +1 h (fork) to +1.5 agent-days (path A);
- M5 about −$5 and −77 min of upload;
- M6 GPU unchanged within ±$1 (the HF pull is ~3-12 min, *est.*, against 3-5 from Spaces);
- M8 unchanged.

**Upload.**
- None needed if Hugging Face keeps the files.
- If it doesn't, our SERVE copy is the fallback: m350 is 139.1 GB, or 77 min at 30 MB/s; m410 is 150.2 GB, or 83 min.
  That is the same as u3's 138 GB / 77 min.

**Hugging Face as the source** (`hf-repo-check.txt`, from the API on 2026-12-03):
- `private: false`, `gated: false`, `disabled: false`; revision `39c05295bc8cdf3bf08415d02cb760a64989be95`, modified
  2026-12-02 05:41 UTC.
- The LFS sha256 of all four `.rad` files equals our `.hfget-manifest-*`. For m350 it is `c4761bd3…c913`.
- The README changed after our download (7,507 vs 10,632 bytes), and the repo added `expert-profile.json` and
  `recipes/`. The weights did not change.
- So the droplet runs `hf download keptn/hy4-flash-exl3 hy4-flash-exl3-v3-m350.rad --revision 39c05295…` and checks
  the sha256. No token is needed.

**The KL numbers.**
- Both measurements use the same reference: 160 prompts, 40,443 tokens, reference PPL 1.9761.
- `kl-stats.md` is an older TP4 run without the f32 Engram eps: u3 0.0384, u4 0.0308. keptn's card is a TP2 run with
  `RADIANCE_HY4_ENGRAM_EPS=f32`: u3 0.0178.
- u4 at 0.031 in the old run is worse than u3's new 0.018, so the gap is the harness (most likely the Engram eps),
  not the file. That is inferred, not measured.
- On the same harness: u3 0.0178, m350 0.0128 (−28%), m410 0.0073 (−59%).
- Our serving should set the f32 eps to match the trainer's HF math, whichever base we use. Check this in M1/M3.

## 4. Risks

**Switching to the m-series:**
1. **Serving route** (mseries-serve). Gate 1 must be repeated on m350. Path A has never been built.
2. **Core precision.** m350 stores core layers 11-15 at 2.5 bits for gate_up (u3: 3.0). The loop re-runs these
   layers, so their noise may matter more than the overall KL suggests. M2's untrained test measures it. m410 (3.5-4
   bits) is the remedy if the cards allow it; the card says m410 is best at TP4.
3. **The upstream repo moves.** keptn purged the IQR repo before. Pin the revision and sha256. The SERVE copy stays
   as the fallback, and the 77-min upload only happens if Hugging Face drops the files.
4. **The format is keptn's.** No outside `mad` reference exists, and the format has versions (decode API v4). That is
   low risk: the oracle is in our tree (Apache-2.0), and our port is bit-exact against it.
5. **Int8 activations in serving** (`exl3i_a8_gemm.hip`). The residual mismatch is the same as u3's.

**Staying on u3:**
1. Our SERVE copy is the only one: purged upstream, and the owner declined a backup.
2. It needs the 138 GB upload, a bucket and a key.
3. Only Code000's fork can serve u3. keptn's current plugin refused it, and keptn has moved to EXL3-first, so the
   fork-drift risk is permanent.
4. Its KL is higher on the same harness (0.0178 vs m350's 0.0128).

**Training on one tier and serving another:**
- **The tiers differ only in expert noise.** All four share the trunk recipe, and m350's trunk is byte-identical to
  u3's.
- **T=1 stays exact on any tier**, because T=1 is stock. Only the T≥2 gain is at risk.
- **The difference between tiers is probably the size of the gain we want to measure** (*est.*). m350 and m410 differ
  from bf16 by KL 0.0128 and 0.0073, the same order as the pilot's 0.01-nat `loop_gain_T2` threshold.
- **The M4 data and the T=1 teacher should come from the tier that is trained.**
- **Recommendation:** train and serve m350, the card's TP2 tier, on our TP2 pair. As a free local experiment in
  M7/M8, also evaluate the m350 adapter on m410 (and on u3, if it is still served). That measures how well the
  adapter transfers between tiers.
- **Training on m410 and serving m350** would put the trainer's teacher closer to bf16 but leave the mismatch in place.
  I don't recommend it unless TP4 serving of m410 becomes the daily setup.

## Files

All in `out/mseries-train/`:
- `rad-info-m350.txt`, `rad-info-v-m350.txt`, `recipe-m350.txt`
- `enc_inventory.py` (copied from u3-native) → `enc-inventory-m350.txt`
- `planes-m350.txt`
- `budget_mseries.py` → `budget-mseries.txt`
- `decode_probe_m350.py` → `decode-probe-m350.log`
- `exl3i_dump.c` → `oracle-compare.log`
- `xcheck_u3_m350.py` → `xcheck-u3-m350.log`
- `trunk_compare.py` → `trunk-compare.log`
- `hf-repo-check.txt`
- `plan-impact.md`

Drive temperatures before the reads: Ubuntu 44°C, SERVE 46-48°C, Windows 43-44°C. About 1.5 GB was read in total.
