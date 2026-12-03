# Review: trainer commit `ef82bf8` (Moonlight and Hy4 backends)

review-trainer2, 2026-12-02. Read from `git archive ef82bf8` (extracted to `src/`), not the worktree.
The diff reviewed is `0d07627..ef82bf8`. Upstream reference: PR 50903 at `0522432a`, the copy in
`.worktrees/trainer/.cache/hy4-upstream/` (`sha` file matches), with the FP8 repo's `config.json` and
`model.safetensors.index.json` at revision `8ae0de27`.
Plugin reference: branch `plugin`, `c138d40` (path A).

## Verdict

**The Hy4 backend is a faithful port, and the adapter export matches contract (c) exactly.** I found no
critical bug and no wrong-math bug. The vendored layers are line-for-line equal to the PR, apart from
the documented changes. The loader maps every tensor it reads to a real key in the FP8 index (0 missing).
The FP8 fn→fnuz re-encoding is exact for all 256 codes. The one high finding is the Moonlight warm-up:
as configured, it cannot fit on one local card. The medium findings are about the runbook describing
features that `ef82bf8` does not have, and about host RAM.

Counts: **0 critical, 1 high, 3 medium, 6 low, 4 info.**

Runs (CPU only, 8 threads, torch 2.15.0+cpu, transformers 4.57.6, safetensors 0.8.0):
- The commit's tests: `12 passed in 2.73 s` (`tests.log`; they need `PYTHONPATH=src` when not pip-installed).
- `probes/keys.py` checks loader keys against the real index; output in `probes/keys.log`.
- `probes/count_fp8.py` gives the parameter breakdown and an independent fnuz decode; output in `probes/count_fp8.log`.
- `probes/keyset.py` lists the export key patterns, shapes and sidecar; output in `probes/keyset.log`.
- `probes/engram_eps.log` is the RMSNorm eps check (see I3).

## 1. Hy4 backend vs PR 50903: checked and correct

| Item | Trainer | PR 50903 | OK |
|---|---|---|---|
| Layer internals | `hy4_layers.py` vs upstream: `diff` shows only (a) default-only RoPE init (config validated `rope_type == default`); (b) the router weight moved to `gate.projection` (an fp32 `nn.Linear`, same math, so LoRA can wrap it); (c) the indexer removed; (d) the Engram split into `lookup()` + `forward(hidden, lookup, mask)`; (e) `maybe_autocast` → `torch.autocast`; (f) `flatten(-2)`/`sum(-2)` in place of dims 2 on 4-D tensors | — | yes |
| Engram placement | `engram_layer` on layer `i` when `i+1 ∈ engram_layer_ids` ([2,12,22,32] → 0-based 1, 11, 21, 31), added to the streams **before** that layer's `attn_hc` (`hy4.py:166-171`) | `DecoderLayer.forward` adds it at the top of the layer (upstream l. 902-903) | yes |
| Anchor rule | `prelude()` runs layers 0-10, then adds Engram(11) to the layer-10 output, and drops lookups `≤ core_start` from the context (`hy4.py:148-153`). No core pass re-adds it. Passes ≥ 1 restart from the gated anchor, so they see it once | brief: "added once at core entry" | yes |
| Plugin agreement | the plugin saves `loop_anchor` after the pass-0 Engram step at `i == loop.start` (`hyv4flash.cpp` c138d40 l. 1569-1579) and skips the Engram on repeats under `anchor` | same point as the trainer | yes |
| Coda Engram 21/31 | the cached lookup rows plus the gate computed on the current hidden (`hy4.py:142-146`, `resume_prelude` l. 155-164) | the gate depends on hidden; the lookup depends on tokens only | yes |
| n-gram ids / mask | `F.pad` shifts with the pad id; mask `ids != engram_pad_id` (`hy4.py:130-139, 108`) | `build_ngram_tokens` (no packing, position_ids `None`) + `build_engram_inputs` (also drops image/video ids, n/a for text) | yes |
| Hash multipliers | redrawn from `lookup_table.max()+1` after loading the map (`hy4_weights.py:104`) | `_init_weights` (upstream l. 1033-1036) | yes |
| Masks | indexed: causal; sliding: causal & `q−k < 512` (`hy4.py:116-120`) | `create_causal_mask` / `create_sliding_window_causal_mask` (`kv > q − window`) | yes |
| DSA at ≤ 2,048 | the dense path is enforced by `length ≤ min(index_topk, 2048)` (`hy4.py:102-104, 125`) | indexer returns the mask unchanged when `kv_length ≤ index_topk` (upstream l. 404-405) | yes |
| Sinks | eager softmax with a concatenated sink logit, dropped after the softmax (`hy4_layers.py:325-335`); the fp32 sink promotes the scores to fp32, as upstream | same function | yes |
| RoPE | interleaved mRoPE section [12,10,10] on head_dim 64, θ 1e7 indexed / 1e4 sliding (from the real config) | same | yes |
| fp32 islands | router weight + bias, `attn_hc`/`ffn_hc`, `hc_head`, sinks, fp32 `lm_head` (`hy4_weights.py:66-69, 125`, `hy4.py:176-177`) | `_keep_in_fp32_modules_strict` (+ `lm_head`) | yes |
| MoE on repeats | `route_rule: fresh`: each pass re-runs `gate.projection` (+LoRA on the logits, before sigmoid and bias), the top-k on biased scores, and the weights from the unbiased scores × 3.998 (`hy4_layers.py:194-219`). The grads reach the router LoRA through `topk_weights` (`fp8.py` `d_routing`) | upstream router | yes |
| T=1 teacher | pass-0 core + coda under `no_grad`, with no LoRA (`runner.py` `hidden_from_anchor`). The test `test_mla_moe_loop_training_and_export` gives bit-equal logits at T=1 vs the layer-by-layer path. With the diff above, that path equals the PR | — | yes (see L4) |
| Loader coverage | every `state_dict` name the loader reads exists in the real FP8 index: **0 missing**. Left on disk: indexer, MTP/draft layers, vision, and the Engram tables in the train phase | — | yes |
| Prelude cache | stores the bf16 anchor (the exact tensor the stock forward would carry, so no precision loss) + bf16 lookup rows for layers 21 and 31. The manifest binds base, revision, dtype, `core_start` and fnuz. Atomic writes (`prelude.py`) | — | yes |

## 2. Adapter export vs plugin.md (c): reconciled

**64,948,288 is exact for core 11-20 / coda 21-28 / S = 7.** The other two figures assumed a different core.
The indexed (32-head) layers in the real config are 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41.

| Group | Core 11-20 (2 sparse + 8 sliding), coda 21-28 (2 + 6) | Core 14-25 (3 + 9), coda 26-33 (2 + 6) |
|---|---|---|
| Entry | 5,111,808 | 5,111,808 |
| Mixers (10 vs 12 × 3,526,656) | 35,266,560 | 42,319,872 |
| Core LoRA A/B (sparse 1,057,792, sliding 1,451,008 per layer) | 13,723,648 | 16,232,448 |
| Core pass/rem deltas (11 modules × 2 × 7 × 16) | 24,640 | 29,568 |
| Coda LoRA | 10,821,632 | 10,821,632 |
| **Total** | **64,948,288** (716 tensors, all F32) | **74,515,328** |

- The plugin-scout's "~74M" is plugin.md (c)'s own size example, which uses core 14-25. It is the right column, exactly.
- The writer's "~69M" (hy4-pytorch.md §3) has no derivation. It was a memory-table placeholder for the older core.
- Keys, shapes and sidecar fields match the (c) tables one to one (`probes/keyset.log`):
  - the `mlp.gate`, `mlp.routed_expert_{down,up}_proj` and `self_attn.linear_gate` export names;
  - out width 8192 vs 16384 by layer type;
  - `kv_b_proj` excluded; layer 0 untouched;
  - sidecar keys `arch`, `hidden_size`, `hc_mult`, `norm_eps 1e-6`, `engram_rule anchor`, `route_rule fresh`, `base`.
- No mismatch with what path B will read. The plugin at `c138d40` (path A) reads no adapter yet.
- One consequence to note: plugin.md's B memory estimate (~0.3 GB F32) should be updated to 0.26 GB.

## Findings (ranked)

### H1. The Moonlight warm-up does not fit on one R9700 as configured
`moonlight.py:55-64` + `cli.py` `_load_backend` (`MoonlightBackend.from_local(path, dtype).to(device)`),
`configs/moonlight-16b-a3b-t2.json` (`"device": "cuda"`).
- **Failure:** The whole model loads onto one device: Moonlight bf16 is 30 GiB on disk, on a 32 GiB card.
  The adapter (~20M × 16 B with AdamW), eager 2k attention scores (16 heads × 2048² fp32 ≈ 0.27 GB a
  layer, ×2-3 transient), the 163,840-vocab head chunks and the runtime context do not fit in the remaining ~1-1.5 GiB.
- That means an OOM at load or on step 1 of the next local phase. warmup.md plans it to "fit two of our
  cards", but the code has no multi-device placement, and the prelude cache is refused for non-Hy4 (`cli.py`
  "Prelude cache is supported for Hy4").
- **Fix (pick one):**
  - (a) Generalise `PreludeCache` / `resume_prelude` to any backend (anchor only, no Engram). In the train phase,
    load layers ≥ `core_start` only: layers 9-26 ≈ 2/3 of the weights ≈ 20 GiB, which fits one card. This also
    rehearses the Hy4 cache path on a real model.
  - (b) Split the layers across `cuda:0`/`cuda:1` with explicit per-layer devices, plus `.to()` at the boundary
    in `run_layer`. Keep the entry, mixers and core on one device.

### M1. The runbook describes a trainer that `ef82bf8` is not
`RUNBOOK-MI300X.md:3, 152, 168` vs `configs/hy4-flash-fp8-mi300x.json` (`"T": 2`), `cli.py` (log keys).
- **The runbook says:** "T sampled from 2 and 3"; the pre-flight "compares the zero adapter at **T=3**
  against T=1"; the CLI "reports … sampled T and gradient norms".
- **At `ef82bf8`:** T is fixed at 2, the pre-flight runs at the config T, and the log has the loss terms,
  tokens, seconds and tok/s only. There is no clipping, grad-norm log or T sampling (stage-1 M1/L1 are still open here).
- **Failure:** the pilot runs T=2 only, and the sidecar exports `t_max: 2`. Of the 64.9M parameters, the
  3,265,152 in slots 1-6 (S = 7) are never trained and never served. The "T=3" pre-flight and grad-norm
  monitoring the operator expects are absent.
- **Fix:** pair the runbook with the stage-1 fix commit and re-check it against that commit's CLI. If T
  sampling lands, set `t_max = max(train_passes)`. Otherwise correct the runbook to T=2.

### M2. The cache job needs ~130 GB of host RAM; the runbook says "CPU-mapped" and gives no RAM floor
`hy4_weights.py:98-104, 132-133` (`_load_lookup` → `safe_open(...).get_tensor` copies each 31.7 GB table
into an owned CPU tensor; in the cache phase all four are loaded), `RUNBOOK-MI300X.md:143`.
- **Failure:** the job loads 126.7 GB of tables, plus per-shard read buffers, plus the page cache. On a 1×MI300X
  VM with ≤ 160 GiB RAM the cache job OOMs. DO's listed 240 GiB shape is fine.
- **Fix:** state "host RAM ≥ 200 GiB" in §1 and correct "CPU-mapped" to "loaded into host RAM". Optionally, use
  `safe_open(...).get_slice()` to gather only the hashed rows, so the tables stay mmapped.

### M3. Real-checkpoint T=1 parity against the PR forward is never run
`tests/test_model_adapters.py:53-69` uses the backend's own `embed`/`run_layer`/`head` loop as "stock".
- The vendored layers equal the PR (§1 diff). The orchestration differs from `HYV4FlashTextModel.forward` and
  is never compared with it: the stream expand, Engram ids and mask, mask building, rotary and head.
  The pre-flight (`cli.py` `_preflight`) only checks student vs teacher, which share all of it.
- **Failure:** a silent orchestration slip would train the adapter against a base that is not Hy4. Examples:
  a stream-layout or Engram-id off-by-one that tiny random weights hide. It would show up only as a T=1
  quality gap in Radiance.
- **Fix:** add one pilot pre-flight step that runs the PR's `HYV4FlashTextModel` on one ≤ 512-token row and
  compares the final hidden state with the backend's T=1 path. Use bf16 tolerance, and run it on a
  reduced-layer config if memory is short. Alternatively, run a tiny-config CPU test with the PR's
  transformers installed in a throwaway venv.

### L1. The throughput floor is skipped on resumed attempts
`cli.py`: the gate fires only when `step <= 10 and step == min(10, args.steps)`. After `--resume` from step
≥ 25, it never fires, yet the runbook (l. 168) says "A new attempt must pass its own first-ten-step
measurement". **Fix:** gate on the first 10 steps *of this process* (count from `start`).

### L2. Pre-flight parity is effectively bitwise on GPU
`cli.py` `_preflight`: `assert_close(student, teacher, atol=1e-6, rtol=0)` on bf16 hidden states.
- The math is exact at init (`a + tanh(0)·… = a`, `+ B·0`), so this should hold. Any GPU nondeterminism
  between pass 0 and pass 1 aborts the pilot after ~1.5 h of setup with no fallback in the runbook.
  Examples: a different hipBLASLt algorithm choice, `topk(sorted=False)` order changing the expert-sum order.
- **Fix:** keep the bitwise check, and on failure report max |Δ| and the logits KL. Have the runbook accept
  KL < 1e-5 as a pass.

### L3. The cache size scales with the shard, not with the 150 steps
`cli.py` `_prepare_cache` caches every row in `train.jsonl` (30.7 KB/token).
- 5M tokens → 154 GB (fits). The data runbook's "15M full" shard → 460 GB, plus 287 GB of weights, exceeds the
  600 GB scratch.
- **Fix:** have the runbook truncate the shard to `steps × tokens_per_step × 1.06` (~5.2M), or add a `--max-tokens` to `cache`.

### L4. The Hy4 teacher/T=1 check uses one 7-token sequence
The sliding-window boundary (512) and the mask/rotary at 2,048 positions are not exercised by any test (tiny
window 4 is). Low risk given the code reading. Add a test with `sliding_window=4` and length ≥ 12 that compares
against an explicit per-query loop.

### L5. The run is not protected from an SSH drop
`RUNBOOK-MI300X.md:45` uses `docker run --rm -it`. Run the container detached (`-d`, no `--rm`) or inside
`tmux` on the host, and `docker exec` in, so a dropped session cannot end a multi-hour run.

### L6. Slots vs T in the Hy4 config
`configs/hy4-flash-fp8-mi300x.json`: `"slots": 7` with `"T": 2` (see M1). If T stays fixed at 2, set `slots: 2`
(or 1) to keep the export small. The contract allows any S ≥ 2.

### I1. FP8 fn→fnuz: correct
`fp8.py:18-29`, `hy4_weights.py:76-95`.
- The bytes are unchanged; the fnuz bias is 8 vs 7, so the same byte means half the value, and the fp32 block
  scales are doubled (an exact power-of-two multiply). OCP −0 (0x80) → 0x00, since 0x80 is NaN in fnuz.
  OCP NaN (0x7f/0xff) → 0x80.
- The OCP max of 448 maps to 0x7e = 224 × 2, so nothing overflows; fnuz 0x7f (240) is never produced.
- My independent decode of all 256 codes is bit-exact (`probes/count_fp8.log`).
- The block-scale shapes are checked against `(E, ceil(N/128), ceil(K/128))`.
- The Triton tile→scale indexing (`BLOCK_N = BLOCK_K = 64`, `s[n//128, k//128]`, both TRANSPOSE_W cases) is correct.
- Non-expert FP8 linears are dequantized from OCP on the host, which needs no fnuz.

### I2. Moonlight: correct
- `DeepseekV3` 4.57 with `rope_interleave=True` (the default) matches Moonlight's remote code.
- `MoonlightRouter` reuses `get_topk_indices` (`no_grad`) and keeps the weights differentiable. Routing is fresh per pass.
- The LoRA sits on the fp32 projection before sigmoid and bias.
- MLA LoRA targets are `q_proj` (q_lora_rank null), `kv_a`, `kv_b` and `o_proj`.
- `e_score_correction_bias` is bf16 after `from_pretrained(dtype=bf16)`, as in stock HF, so the teacher equals stock.

### I3. Engram RMSNorm eps: not an issue
`nn.RMSNorm(eps=None)` on bf16 resolves to the fp32 epsilon in ATen (`probes/engram_eps.log`: identical
output to eps 1.19e-7 for a 0.003-magnitude row). That matches the plugin's default `RADIANCE_HY4_ENGRAM_EPS=f32`.
Re-check this once on the ROCm 2.9.1 image (a one-liner) as part of the pre-flight.

### I4. Runbook numbers check out
- Tokens: 150 × 32,768 = 4.92M. At 500-1,000 tok/s that is 1.37-2.73 h, and 6.8 h at the 200 tok/s floor (64.8 GFLOP/token at
  T=2 → 200 tok/s ≈ 1% of MI300X dense bf16, a sane floor).
- Cost at the quoted $2.59/h: about $7-13 healthy and about $25 at the floor. Both are well under $100, and the stop
  rules bound the worst case. I did not verify the DO price; the runbook already says to check the quote.
- Disk: 287 GB weights + 154 GB cache + ~5 GB checkpoints (6 × ~0.8 GB adapter+AdamW) ≈ 450 GB < 600 GB.
- HBM: experts L11-41 = 31 × 512 × 7.08M ≈ 112 GB FP8, plus ~10 GB bf16 non-expert, 1.5 GB fp32 head and
  ~1 GB optimizer. Activations are small because rows run one at a time with accumulation. This fits in 192 GB.
- Versions exist: ROCm 7.2.4 / PyTorch 2.9.1 image (not verified here), transformers 4.57.6 and safetensors 0.8.0 (both installed here).
  `nn.Buffer` and `float8_e4m3fnuz` exist in torch 2.9.
- The pre-flight Triton probe's shapes and argument order match `FrozenFP8GroupedMoEFn`.
- 3-hour rule: setup 0.5 h + download ≤ 0.8 h + cache 0.25-0.75 h + load ≈ 1.5-2 h, so it fits.

## Files
- `REVIEW.md` (this file), `tests.log`
- `probes/keys.py` + `.log`, `probes/count_fp8.py` + `.log`, `probes/keyset.py` + `.log`, `probes/engram_eps.log`
- `src/` (the archived commit; the venv and uv cache have been deleted)
