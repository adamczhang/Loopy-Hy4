# m3-decoder review (read-only)

m3-decoder-review, 2026-12-03. Reviewed the uncommitted changes in worktree
`t3-60f3b059-b99a7a52d2cefade` (branch `t3/implement-m3-decoder`, base `79b9367`): 9 files, +1,161/-7.
I made no edits and ran no GPU work or builds. The porter's report was not used as evidence.

## Verdict

**No blockers in the CPU reference.** The decoders are bit-exact against independent C references for every
encoding and rate in the m350 text container. The layer mapping matches the engine's own maps wherever I could check
it. The base is frozen, and activation and router gradients flow. The FP8 path is unchanged. Findings are 3
should-fix and 5 nits. The pilot still depends on the GPU decode and on full-model parity (section 6).

## What I ran (light CPU only, worktree untouched)

- `tests/test_rad.py`: **19 passed, 0 skipped.** Both oracles compiled from the worktree's `engine/` (c9e93c74):
  keptn's `exl3i_decode.c` + `exl3_decode.c`, and the engine's `core/format/encoding.cpp` with the unmodified
  `grid_tcq_decode`/`rb_round` from `libquant/lq_grid.cpp`. Full trainer suite: **51 passed** (FP8/Qwen/Moonlight
  paths included).
- An **inventory of all 43,657 entries** (text plus `v.`/`dfly.`). The text trunk uses 11 distinct (scheme,
  transform, planes) combinations, and the decoder handles each one. The routed-expert rates on file are
  gate_up {2.5, 3.5, 4} and down {3, 3.5, 4.5}. The suite covers all six. No trellis tensor has a short final run.
- **26 extra oracle cases, all bit-exact (uint32 compare).** They cover the run-128 trellis (`ffn_gate_up_shexp`,
  layer 0's `ffn_gate_up` last rows), `attn_q_rope` and `attn_gate` from 0, `ffn_latent_in`, the i8+FWHT
  `ffn_down_shexp`/`ffn_latent_out`/layer 0's `ffn_down` (K=13824), the last rows of `blk.31.engram_table`, more
  experts (300, 77, 400, 3), and expert edge rows (rows 0..130 and the last 131).
- `_config` against the file's `text_config.*`: every scalar field comes from the file, and the 4 derived fields are
  set from it. Engram `engram_mult` equals HF's `draw_hash_multipliers` on all 4 Engram layers, so the RAD and FP8
  hashes agree.
- **Engine cross-checks.** The q_b head-major split in `hyv4flash_attn.h:242-257` is the exact inverse of
  `_join_queries`. Rope is `gptj` (interleaved), which matches HF's `rotate_half`, and the engine applies no
  permutation. Gate rows come first in the fused gate_up, both in the MLP and the shared expert
  (`hyv4flash_mlp` header :23) and in the routed experts (`moe.h:389`).

## Findings

| # | Where | Sev | Failure scenario | Fix |
|---|---|---|---|---|
| 1 | `hy4_rad.py:154,175,179-180`, `rad_weights.py:59-80` | should-fix | Every quantized trunk projection is a `RadLinear` in all 42 layers, so it is re-decoded on the CPU on every call: forward, checkpoint replay and backward, times T passes. Eager CPU decode then dominates the step. DESIGN.md budgets "up to 9.2 GB non-routed trunk" as resident, but the code never keeps it resident. If the pilot starts before the Triton seam exists, $/step explodes. | Decode the trunk once to resident BF16 on the device (about 4-9 GB fits on MI300X). Keep just-in-time decode only for routed experts. At least make residency a provider option. |
| 2 | `rad.py:67-72` via `hy4_rad.py:224` | should-fix | `RadFile` hashes all 139 GB on **every** `_load_backend` call (cache, train, online). That is about 1-2 min a load in the cloud. Locally it is a 139 GB SERVE read each time, which is heavy disk work under the drive-temperature rule, and it happens even for short CPU checks. | Verify once (bootstrap, or a stamp file keyed by path+size+mtime+sha), or add an explicit `verify: once|always` option. Keep `always` for the pilot's first load. |
| 3 | `tests/test_rad.py:108-116,165-168` | should-fix | The suite never exercises the run-128 trellis (`ffn_gate_up*`), `ffn_latent_in/out`, the shared expert, layer 0's dense MLP, or expert edge rows. All of these pass today (my 26 extra cases), but a later decoder change (the Triton port reuses this as its reference) could break them unnoticed. | Add the cases listed above to the parametrize lists. They run in about 3 s. |
| 4 | `hy4_rad.py:98` | nit | `fp8_embedding=False` is set only in `_load_engram_lookup`, which never runs in the `train` phase. So the coda Engram layers 21/31 run `_fp8_round_trip` on the cached E4M3 rows in train, but not in cache or online. I measured the round trip as idempotent on 4,096 real `blk.21` rows (0 values changed), so there is no effect today, but the phases are inconsistent. | Set `memory.fp8_embedding = False` in `_load_engram_projections` (every RAD Engram layer). |
| 5 | `hy4_rad.py:135-138` | nit | The RAD path forces f32-eps Engram RMSNorms, while the FP8 path keeps `nn.RMSNorm(eps=None)` (dtype eps, 2⁻⁷ in bf16). That is deliberate (it matches `RADIANCE_HY4_ENGRAM_EPS=f32`), but the two bases now differ in Engram math, not only in weights. Serving without the env var would mismatch the trainer. | Record it in DESIGN.md and in the M2/M3 serve scripts, and make the parity run assert the env var. |
| 6 | `hy4_rad.py:47-77` | nit | `_config` skips the checks that `Hy4Config.from_local` makes (`enable_ihc`, `gated_mla`, `sandwich_norm`, sigmoid router, `swa_*` dimension overrides). The file sets them all to 1 today, and the shape checks would catch most dimension drift. | Apply the same flag and `swa_*` checks to the metadata. |
| 7 | `tests/rad_trunk_oracle.cpp:20-48` | nit | The trunk shim builds each `RadEncoding` from a hard-coded `kind` rather than from the file's own encoding table. So the suite proves that the decode math matches the engine, but not that `rad.py` parses the file's encoding the same way the engine does. A mismatch would mostly fail loudly, because `rad_decode` rejects unknown layouts. | Covered by the engine-linked `rad-decode-dump` (plan M3 step 5), which uses `RadFile` + `enc_view` on the real entry. |
| 8 | `configs/hy4-flash-m350-mi300x.json:7` | nit | `tokenizer_path` points to an unpinned `/scratch/...` directory. The `.rad` and keptn's repo carry no tokenizer, so the token ids for the data, stop tokens and think tokens rest on an unrecorded source. | Pin the tokenizer source (Tencent repo + revision, or a sha of `tokenizer.json`) in the config and the bootstrap. |

## Checklist answers

1. **Decoders.** The u5 trellis (runs 128 and 256), i8×bf16/128 with and without FWHT, E4M3 Engram rows with a bf16
   per-row scale, plain bf16/f32/i32/i64, and EXL3 `mad` at every on-file rate are all bit-exact in f32 against the
   engine's `enc_decode_rows`/`grid_tcq_decode` and keptn's `exl3i_decode_rows`. These are independent references,
   not the code compared against itself. Covered cases: unaligned starts, the suh/suh.1 boundary, the first and last
   rows, and random unsorted or repeated Engram gathers. All structs are explicitly little-endian. Rates of 1/8 steps
   and sub-1-bit salts are implemented but have no file instance, so they are untested; m350 doesn't use them.
2. **Layout.** All non-square tensors are shape-checked against the trainer's modules. The q_b join, gate-first
   splits, rope convention, Engram joined heads and hc order, and branch scales by index are correct by the engine's
   maps. Only the square routed `down` (1536×1536) cannot be checked by shape. Its orientation rests on the
   mseries-train xcheck against u3 (corr 0.987), which GPU parity must confirm. The trainer has no DSA indexer
   tensors (`index_*`), which is pre-existing and equivalent to dense attention at seq ≤ `index_topk`=2048.
3. **Frozen base.** No parameters; `requires_grad` is false everywhere, so the optimizer only sees
   `adapter_tensors()`. Decoded weights are temporaries: never saved by autograd, re-decoded in backward, and
   per-expert, with no layer-wide BF16 bank. Activation and router-weight gradients are tested, and the LoRA wrapper
   accepts the parameterless `RadLinear`. The cost is finding 1.
4. **Teacher and student both use m350.** The T=1 teacher comes from the same backend (`return_teacher`). The
   sha256 `c4761bd3…c913` matches `.hfget-manifest-…m350.rad` and is enforced at load. The revision is recorded in
   the cache and checkpoint identity, and pinned in the config, but nothing checks it beyond the content sha, which
   is enough.
5. **FP8 path.** Unchanged: the dict `base` goes through untouched, `read_rows=None` keeps the old branches, and
   51/51 tests pass.

## 6. What is still unchecked, and what the M3 GPU parity step must cover

- **The full-file sha of our SERVE copy has never been computed** (only the HF manifest was compared). Run it once
  locally under the temperature rule, and on the droplet after `hf download --revision 39c05295…`.
- **The Triton/device decode does not exist yet.** It must match `decode_rows` bitwise in f32 (then BF16 RNE) on all
  6 expert (kind, rate) pairs and every trunk format above, including the run-128/256 trellis and the suh.1 half.
- **The engine-linked `rad-decode-dump`** (plan M3 step 5): decode the same entries through `RadFile`/`enc_view`
  from the file itself (closes finding 7).
- **Full-model parity against Radiance m350**: the fork `de153052`, `fork-tp2-nospec-m350.yaml`,
  `RADIANCE_HY4_ENGRAM_EPS=f32`, and `RADIANCE_HY4_TAPS` at ~256-token rows.
  - Condition on Radiance's router top-k and indexer choices.
  - Allow for Radiance's rotated int8 activations.
  - Compare per-layer hidden states and final logits (KL and top-1).
  - Cover the dense layer 0; the Engram layers 1, 11 (anchor), 21 and 31; one SWA (64-head) and one indexed layer;
    layer 41 and the f32 head.
  - Check the routed `down` orientation and the gate/up halves explicitly.
- **One GPU train step on the RAD backend.** Build a `LoopRunner` and check that student == teacher at T=1. Measure
  the memory peak against the ~128 GB budget and the decode ms per layer visit.
