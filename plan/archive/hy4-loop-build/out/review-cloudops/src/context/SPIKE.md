# Phase 0 spike: looped QFN as a fork of the stock `qwen4exp` plugin

Written 2026-12-02 by subagent `spike` (lane `cpu`, read-only). Radiance at `fe12b49a` (v2.4.1), main
checkout. Reference loop code read from `alesha-pro/Strata` branch `feat/looped-qwen4exp`, head `aebf1cfa9b40`
(files `vllm_looped_qwen38/vllm_looped_qwen38/{layers.py, modeling_looped_qwen4_exp.py, loop_guards.py}`,
`engine/include/strata/kernels/loop_adapter.hpp`, `engine/src/kernels/cuda/loop_adapter.cu`).
Paths below are relative to the Radiance checkout unless they say otherwise.

## 0. Verdict

| Q | Question | Doable without a core change? |
|---|---|---|
| a | Per-pass GDN/QSA state as extra layer slots in the existing KV groups | **Yes.** Groups take any non-negative, non-contiguous layer ids; paging, prefix cache, checkpoints and speculative rollback all work per bound layer. |
| b | LoRA (+ per-pass deltas) on the rotated int8 trunk; HC values for the entry gate and mixer | **Yes, with plugin-side changes only.** Every LoRA'd projection has its plain bf16 input and output as a buffer, *except* three fusions (decode router GEMM+top-k, the IQR shared-expert gate_up fold, and the shared expert's down input when no bf16 copy is asked for). Each fusion has an unfused path that is already declared. The fork turns the fusion off on looped layers and asks for the bf16 copy. The wide stream is a buffer (`h_wide`) after every block. |
| c | Adapter file read by the plugin | **Yes.** Options come from env vars (in-tree precedent). The plugin allocates and uploads device memory itself, the same way the core uploads the control vector, and passes the pointers as raw operands to `lora_shrink`/`lora_expand`, which take A/B as operands, not weights. |

**Gate: passed.** No core-engine change is needed. Engine assumptions the fork must respect are in section 5 (risks).

## 1. (a) Per-pass state: virtual layer ids in the stock KV groups

Evidence:
- `rad_bind_layer_kv(b, layer, g)` only appends `layer` to the group's list (`core/build/rad_builder.cpp:357-367`;
  ABI `abi/rad_builder.h:553`). The one check is `layer >= 0`.
- At run time the core maps an absolute layer id to the group-local slot through a lookup table:
  `layer_slot.assign(hi+1, -1); layer_slot[ls[i]] = i` (`core/runtime/kvbind.cpp:22-27`). The ABI states this:
  "Bound layers need not be contiguous" (`abi/rad_runtime.h:979-982`, `rad_kv_layer_index`).
- A group's per-sequence size is `n_layers = layers.size()`. One page or state slot covers every bound layer
  (`core/mem/kv.cpp:144`, and `bytes_per_block = ... * p.n_layers` just after it). So extra layers are allocated,
  paged, prefix-cached and checkpointed with the sequence automatically. Prefix-cache checkpoints copy the whole
  slot "group by group, a layer's state after another" (`core/runtime/issue.cpp:1577-1580`).
- In-step checkpoints (`ckpt_cut`) are per (group, layer): `rad_ckpt_snap(c, group, layer)` resolves the layer through
  the same table (`core/runtime/issue.cpp:1581-1607`; `snap_done_` sized by `layer_slot`, `core/runtime/ctx.h:314-325`).
  The engine copies end-of-step state for any layer the step did not snap.
- Blocks take the layer only as an **issue-time operand**: `kv_cache(group, layer)` is `RAD_KV(group, layer)`
  (`arch/common/rad_arch.h:1471`). GdnQ keeps `int layer` (`arch/common/rad_block_gdn_q.h:106`, set `:190`) and uses
  it in `kv_cache(kv_state|kv_conv, layer)` (`:467, :478, :552-584, :612-650`) and `rad_ckpt_snap` (`:628-629`).
  QsaIndexer binds its layer in `kv_qsa_tail` and `kv_qsa_bkey` (`arch/common/rad_qsa.h:224, :248-269`) and snaps the
  tail (`:353`). AttnGatedQ uses `layer` for its cache and KV-stream staging (`rad_block_attn_gated_q.h:628-631, 745-749`).
- Precedent: the MTP head declares at layer id `g.n_layer` (= 48) in `kv_attn`
  (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:743` comment, `:1613`).
- Stock groups: `kv_attn` (`:743`), `kv_gdn_state` (`:752`), `kv_gdn_conv` (`:760`), `kv_qsa_tail` (`:780`),
  `kv_qsa_bkey` (created by the first QSA declare). Binding: attention `:1261`, GDN `:1297-1298`.

**Design.** For pass p = 1..T-1 and core layer l in 16..31, the virtual layer id is `VL(p,l) = 64 + (p-1)*16 + (l-16)`:
64..79 at T=2, up to 175 at T=8. These ids are unique per group and clear of 48 (MTP). They are used **only** for KV
binding: weights keep `grp_layer(l)`, and routing reports and cvec use the real `l`.
- At declare, after the stock layers: for each pass and layer, `rad_bind_layer_kv(b, VL, kv_state)` and `kv_conv`
  (GDN); `kv_attn`, `kv_qsa_tail`, `kv_qsa_bkey` (QSA).
- The pass-p block is a **copy of the declared block struct with `layer = VL`**: `GdnQ g2 = lay.gdn; g2.layer = VL;`
  and likewise for `AttnGatedQ` and `QsaIndexer`. The ops (`rad_op` handles), weights and buffers are shared, and only
  the KV operand changes. No weight is declared twice, so no VRAM is duplicated. Issuing a declared op several times
  per step is already done (`step_pipelined` issues per piece, `qwen4exp_fp8.cpp:1741`).
- Snapshots follow for free: the copied block calls `rad_ckpt_snap(c, kv_state, VL)`.
- Cost per sequence per card (TP2): each extra GDN layer is about 1.5 MiB of f32 state (24 v-heads x 128 x 128 x 4 B)
  plus a small conv window. Each extra QSA layer is one KV head x 256 x (K+V) per token, plus the tail and block keys.
  At T=3 that is +24 GDN layers (~36 MiB per sequence) and +8 attention layers (~+8 KiB per token, about +1 GiB at
  128K tokens). The KV budget shrinks by about 21/13 per token.

## 2. (b) Where each LoRA target lives, and where x and y are bf16 buffers

The trunk's int8 linears are stored rotated (`m.trunk_rot`, `qwen4exp_fp8.cpp:801-804`). Codes are produced by the
producer (the HC read, a gated quantiser, the attention gate or the GDN epilogue) and fed to `gemm_nt_q i8a8h`. In
every case the plugin also keeps or can request the **plain bf16** value. The table lists the buffer the LoRA reads
(x) and adds into (y). All are per rank at TP2.

| Target | x (plain bf16 input) | y (projection output) | Fusion to avoid | Evidence |
|---|---|---|---|---|
| GDN in_proj_qkv, in_proj_z | `a_x.x` (HC read writes it always) | `gdn.w.in.x` = per rank `[q_r\|k_r\|v_r\|z_r]` (row parts k,k,v,v), bf16 | none | `rad_block_hc.h:229, :276`; `rad_block_gdn_q.h:261-263`; `qwen4exp_fp8.cpp:971` |
| GDN in_proj_a, in_proj_b | `a_x.x` | `gdn.w.ab` = per rank `[a_r\|b_r]` bf16 (**a before b**; vLLM's `in_proj_ba` is b,a) | none | `rad_block_gdn_q.h:226` (`map_concat {in_a,in_b}`), `:293-296` |
| GDN out_proj | `gdn.w.o.x`: the gated-norm output, always written (also by the `_had` fold) | `a_x.x` (the block's output, a partial sum before the all-reduce in the HC write) | none | `rad_block_gdn_q.h:332-341, :362-368, :408-412`; `docs/OPS.md:347` (`→ o, o_q, o_scale`) |
| QSA q_proj (q+gate) | `a_x.x` | `attn.w.qg` `[n_head_r, 2*256]`, q and gate **interleaved per head** as in HF | none | `rad_block_attn_gated_q.h:33, :343-345` |
| QSA k_proj, v_proj | `a_x.x` | `w.k`, `w.v` (raw, before norm/rope/store) | none | `:346-351` |
| QSA o_proj | `w.attn.x`: the **gated** attention output, written back in bf16 by `gate_had_quant_i8g` (dense) and by `attn_paged_gate_had_quant` (sparse merge) | `a_x.x` (partial) | none | `:536-542, :561-575, :588` |
| MoE router `gate` | `a_x.x` (FFN read) | `moe_logits` `[T, 512]` (`g.act_dtype`) | **`router_gemm_topk_scatter`**: the decode-size fused GEMM+top-k never writes logits. Use the declared pair `op_router` (gemm_nt) + `op_topk_scatter`/`op_topk` on looped layers. | `rad_block_moe_q.h:1069, :1862-1880`; `qwen4exp_fp8.cpp:993` |
| shared expert gate_proj, up_proj | `a_x.x` | `w.sgu` per rank `[gate_r\|up_r]` (shared_lo..hi block slice) | **`decl_gated_fold_iqr`** (IQR gate_up with SwiGLU+rotating quant in the epilogue, ≤16 rows) never writes gate/up. Use the declared pair (gate_up GEMM → `gq_sh`) on looped layers. | `rad_block_moe_q.h:1790-1795, :1804-1811` |
| shared expert down_proj | `w.sff.x`: written only when `gq_sh` is declared with `want_x`. `gated_had_quant_i8g` has an optional bf16 output "that receives the UNROTATED product", so request it. | `w.sout` (before the gather applies sigmoid(shared gate)) | the fold above | `rad_block_moe_q.h:1797-1799, :1812-1816`; `libr4d/r4d_rows.cpp:10768-10776` |

HC values: the wide stream `h_wide` `[T, 10240]` bf16 (`qwen4exp_fp8.cpp:823`) is updated **in place** by every
block's write (`hc_write`/`ar_hc_write` write `w.h`, `rad_block_hc.h:308-334`). So after the write of layer 15 it
*is* the anchor, after layer 31 it *is* m_prev, and before layer 16+i's mix read it is what the mixer modifies.
vLLM's "deferred HC" is a scheduling trick with the same math. The control vector's `HcProject` sits right after
each layer's FFN write (`qwen4exp_fp8.cpp:1354`). The reference has no control vector (see risk R6).

**Ops for the low-rank terms: `lora_shrink` + `lora_expand`, declared by the plugin.** Schema in `docs/OPS.md:136-137`:
`t[m,j] = Σ_k x(m,k)·A[s,j,k]` and `y[m,n] += scale[s,n]·Σ_j t[m,j]·B[s,n,j]` with per-row slot `s`. Both take
`lora_a`/`lora_b`/`scale`/`slot` as **plain operands** (`RAD_OPD_IN`, not weights). libr4d (gfx12) serves them at
any M/K/N, `1 ≤ R ≤ 65536`, with row and column strides honoured, bf16 A/B, f32 t and scale, and bf16/f32 y
(`libr4d/r4d_rows.cpp:11596-11630`; tiled WMMA rows plus scalar rows). So column views of `w.in.x` and `w.sgu` work
directly. The core's runtime-LoRA machinery (`docs/LORA-ROTATED.md`) is **not** usable: it attaches one adapter per
weight site, and the passes share the weight but need different B.

## 3. (c) Adapter loading and options

- No path or extras reach the plugin. `RadModelMeta` has container header keys only (`abi/rad_builder.h:21-52`).
  `RadBuildCtx` strings are `scope`, `calib_dir`, `expert_split`. There is no YAML-to-env pass-through in `core/`
  (no `setenv`).
- **Options by env var**, the in-tree precedent (`arch/common/rad_arch.h:126-164`, `RADIANCE_CALIB_*`):
  `RADIANCE_LOOP_ADAPTER=<path to ckpt_final.safetensors>` (plus the sibling `.json`), `RADIANCE_LOOP_PASSES=T`
  (1..8, default 2 when the adapter is set). Fallback: `$RADIANCE_HOME/loop/ckpt_final.safetensors`, found from the
  plugin's own path via `dladdr`. No adapter, or T=1, means the stock plugin bit for bit: declare nothing extra and
  issue nothing extra.
- **Upload precedent (control vector).** The core binds the rank's device, then uploads outside the arena
  (`core/engine_bringup.cpp:1693-1702`, comment "not a weight... not an activation") with
  `rad_dev_alloc(RAD_MEM_DEVICE)` + `rad_stream_create` + `rad_memcpy_async` + `rad_stream_sync`
  (`core/cvec.cpp:434-457`). The plugin passes it at issue as `praw(dir, RAD_F32, n)` (`rad_block_hc.h:502`). The
  plugin's declare runs on that same device-bound rank thread, and `rad_dev_*` is exported ABI (`abi/rad_device.h:55, 74`;
  the plugin already uses it for pinned memory, `qwen4exp_fp8.cpp:1721`).
- **Plan:** in the real declare (not `shape_probe`): mmap the safetensors file and parse the JSON header (small,
  vendored parser). Fold per pass on the host in fp32 (section 4), slice per rank, round to bf16 (A/B) or keep f32
  (scales and vectors), and upload once to one device allocation per rank. Keep the pointers in `g_model[slot]` and
  free them in the plugin's teardown (`qwen4exp_fp8.cpp:343`, where `pipe_cu_h` is freed). Persistent `slot` arrays
  (`[max_tok]` i32 of zeros) are uploaded the same way. VRAM: about 0.2-0.3 GiB per card. Mixers and entry are
  replicated (~90 MB bf16); core LoRA B is per pass (x(T-1)).

## 4. Loop math spec (single source for the phase 1 reference and the phase 2 port)

Notation: H = 2560, hc = 4, D = hc·H = 10240. A "grouped RMSNorm" works on each 2560 stream of a row:
`gn(x; w)[s] = x[s] / sqrt(mean(x[s]²) + 1e-6) * w[s]` (gain is `w`, **not** `1+w`; eps 1e-6). The per-stream RMS
`rms(a)[s] = sqrt(mean(a[s]²) + 1e-6)` is broadcast over the stream. Computation is fp32; the hidden state is bf16.
Config (`ckpt_final.json`): core = [16, 32), mode `gated_workspace`, lora_rank 16, lora_alpha 32 (scale 2.0),
mixer and entry rank 128, coda_lora_layers 8, per_pass_conditioning true, `loop_cd_omega` 0.

**Pass indices.** Pass 0 is stock. For pass p = 1..T-1: `p_idx = p-1`, `rem_idx = T-1-p`, each clamped to
[0, n_slots-1] = [0, 6] and to `max_slot`. Strata: `max_slot = t_max-2` with `t_max` = 3 by default and the JSON's
null not overriding it, so `max_slot = 1` (`loop_adapter.cu:685`, `loop_adapter.hpp:65`). For T ≤ 3 no index exceeds
1, so the clamps never bite. For T > 3 use Strata's rule (open: vLLM's `_effective_max_slot` was not read).
`slot(X) = X_pass[p_idx] + X_rem[rem_idx]`.

**Forward (T ≥ 2)** (`modeling_looped_qwen4_exp.py:824-1000`):
```
h = embed → 4 copies (hc_enter);  layers 0..15 (stock, PLE at layer 1)
anchor = h                                                     # after layer 15's FFN write
layers 16..31 (pass 0: stock, own KV = the real layers);  m = h     # m0
for p in 1..T-1:
    x = Entry_p(anchor, m)
    for i in 0..15:   x = Mix_{p,i}(x, m);  x = Layer_{16+i}^{(p)}(x)   # LoRA'd, KV at VL(p,16+i)
    m = x
h = m                                    # LoopCD-Hidden: omega 0 → identity (loop_guards.py:274-275)
layers 32..39: stock + coda LoRA (no pass terms);  layers 40..47 stock;  final HC mixer → lm_head
```
T = 1: no entry, mixer, LoRA or coda LoRA at all (`load_loop_adapters` returns early). Exactly stock.

**Entry_p** (`layers.py:90-162`), weights `workspace_entry.*`, the same tensors for every pass:
```
gs = tanh(g_state_base + slot(g_state))        [D]     # tanh only here
gm = g_mix_base + slot(g_mix)                   [D]
ns = gn(m; norm_s.weight);  na = gn(anchor; norm_a.weight)
s_hat = ns * rms(anchor)
delta = ([ns | na] @ entry_aᵀ) @ entry_bᵀ        # entry_a [128, 2D], entry_b [D, 128], fp32
out = anchor + gs*(s_hat - anchor) + gm*delta  → bf16
```
**Mix_{p,i}** (`layers.py:165-234`), weights `core_steps.i.mixer.*`. `m` is the **previous pass's final core output**,
the same for all 16 i:
```
g  = gamma + slot(gamma_pass/gamma_rem)               [D]
dk = delta_kappa + slot(dkappa_pass/dkappa_rem)       [D]
delta = (gn(m; norm.weight) @ mix_aᵀ) @ mix_bᵀ        # mix_a [128, D], mix_b [D, 128], fp32
out = x + dk*x + g*delta  → bf16
```
**Per-pass LoRA** (`layers.py:634-668`, `fold_lora_pair`), key `core_steps.i.layer.<module>`:
```
gate[j] = 1 + pass_delta[p_idx][j] + rem_delta[rem_idx][j]         j < 16
B_eff = lora_b * (gate * alpha/r)   (column j of B scaled);  A = lora_a   → both rounded to bf16
y += (x @ Aᵀ) @ B_effᵀ          # on the projection output, x = the projection's own input
```
Coda (`coda.j.*`, layers 32+j, j < 8): the same with `gate = 1` (no pass terms). Coda has GDN LoRAs on 6 layers,
QSA on 2 (35 and 39), MoE router and shared expert on all 8. The core has GDN on 12 layers, QSA on 4, MoE on 16.
Output row layout of each B is the HF module's: `in_proj_qkv` = [q 2048 | k 2048 | v 6144] (16 k-heads, 48 v-heads,
dim 128), `in_proj_z` [6144], `in_proj_a/b` [48], `q_proj` [24 heads x (q256|gate256)], `k/v_proj` [2 x 256],
`gate` [512 experts], shared gate/up [640]. Inputs of the row-parallel ones: `out_proj` [6144 = 48 v-heads],
`o_proj` [6144 = 24 heads x 256], shared `down_proj` [640].
`dflash_bridges.*` is ignored (out of scope).

## 5. Proposed design (fork `LAB/Projects/radiance-looped-qfn`)

Files: a copy of `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` plus forked copies of `rad_block_gdn_q.h`,
`rad_block_attn_gated_q.h` and `rad_block_moe_q.h`. These are header-only and compiled into the plugin. Add a hook
member: an optional callback or "post-GEMM" op list issued right after a named GEMM, and a "no fusion" flag. Plus a
new `loop_adapter.{h,cpp}` (load, fold, slice, upload) and `loop_kernels.hip` (3 tiny kernels, below).

Declare (only when the adapter is present and T ≥ 2):
1. Load and fold everything (section 4). Upload per rank.
2. Bind the virtual layers (section 1).
3. Declare `lora_shrink` / `lora_expand` op handles once per distinct (K, R) and (N, R) shape. Shapes repeat
   across layers, so about 15 ops in all.
4. PERSIST buffers: `anchor`, `m_prev` `[max_tok, D]` bf16; `t_lora` `[max_tok, 64]` f32; `z_mix` `[max_tok, 16·128]` f32;
   `cat` `[max_tok, 2D]` bf16; `u` `[max_tok, D]` bf16; optionally `d_f32` `[max_tok, D]` (exact-rounding mode).
   PERSIST keeps them out of the liveness packing. Also declare one inert loop op after layer 31 that `rad_op_reads`
   every trunk buffer the passes reuse. Liveness is computed over the *declared* list (`spec.md:444`), so this pins
   them live across the point where passes run.
5. Looped layers set the MoE "no fusion" flags: unfused router pair, no IQR shared fold, `gq_sh` with bf16 out.

Step (serial path first; `pipe_on` forced off when the loop is on):
- After layer 15: copy `h → anchor`. After layer 31: copy `h → m_prev`.
- Entry: kernel `loop_entry_pre` (per row and stream: rms(anchor), rms(m), writes `cat = [ns|na]` bf16 and
  `h = anchor + gs*(ns*rms(a) - anchor)`), then `lora_shrink(cat, entry_a, R=128, K=2D)` and
  `lora_expand(h, entry_b, scale=gm)`.
- Per pass: `loop_mix_norm` writes `u = gn(m_prev; 1)` once. The norm gains are folded into the A's:
  `A'_i = mix_a_i ⊙ w_i`. **One** shrink `t = u @ [A'_0;…;A'_15]ᵀ` (R = 2048). Then per layer i:
  `loop_scale_cols` (`h *= 1+dk_i`) and `lora_expand(h, mix_b_i, t[:, 128i:128(i+1)], scale=g_i)`.
- Per looped layer: issue the copied block structs. At each hook: one shrink over the shared input (GDN: A stacked
  `[qkv;z;a;b]` R=64; QSA: `[q;k;v]` R=48; FFN: `[router;sh_gate;sh_up]` R=48). Then one expand per output buffer, with
  a zero-padded B so a single expand covers stacked targets (exact; `scale` = ones). The row-parallel targets
  (out/o/down) shrink the rank's input shard against the rank's A column slice and expand into the partial `a_x.x` or
  `w.sout`. The all-reduce in the HC write then sums the partial deltas, which is exact.
- Slots: S = 1 for every pool, the slot array is zeros, and the pass is chosen by which B pointer is passed (one
  `B_eff` per pass). Coda uses the same hooks with its own pool.
- Speculative verify, tree verify, the `ckpt_cut` split, MoE passes (`c.rows` slices) and spanned pieces: the hooks
  run inside the block's own row slicing, so they inherit it.

Kernels: low-rank GEMMs use the existing `lora_shrink`/`lora_expand` (WMMA, f32 accumulate). New code is three
elementwise or row-reduction kernels (`loop_entry_pre`, `loop_mix_norm`, `loop_scale_cols`, about 150 lines of HIP).
They are launched as plugin-private kernels on `rad_stream(c)` with `rad_buf_ptr` pointers. This is sanctioned by
`abi/rad_runtime.h:1065-1066` ("the rare plugin-private kernel"). The AQL backend interposes every plugin's
`hipLaunchKernel`, so the launches are recorded and replayed with the step (`core/device/aql.cpp:10-14`,
`abi/rad_runtime.h:1-4`). The alternative is a 3-op out-of-tree kernel library like `plugin/lora_plain`.

Size estimate: about 1,300-1,700 lines new or changed.
- Loader and fold: ~450 lines.
- Declare: ~300 lines.
- Step: ~300 lines.
- Hooks in 3 forked headers: ~200 lines.
- HIP: ~150 lines.
- Unit tests against the Python reference: ~300 lines.
No new GEMM kernel.

## 6. Risks and open points

- **R1 Precision.** Entry and mixer weights are fp32 in the reference, but `lora_shrink/expand` read bf16 A/B:
  ~2⁻⁹ relative error on the rank-128 deltas. The mixer update `x*(1+dk) + g*delta` rounds twice in bf16 unless the
  f32 `d_f32` path is used (one more pass over D per layer). Projection LoRAs match vLLM's bf16 folding. Phase 3
  needs tolerances, not bit equality, for T ≥ 2. If drift shows up, write an f32 rank-128 kernel.
- **R2 Decode cost.** About 10-12 extra launches per looped layer-pass: shrink/expand pairs, the unfused router and
  shared-expert pair, and the mixer. That is roughly 250 per step at T=2 including the coda, an estimated +0.5-1 ms on
  a ~12.5 ms step, on top of +33% layer work. Expect T=2 decode around 170-190 tok/s against ~248 (the PLAN's range
  holds).
- **R3 Prefill pipelining.** `step_pipelined` and the two-lane overlap are off in the first cut (serial only).
  Spanned steps keep working but need the hooks in the span path too.
- **R4 Engine assumptions to respect** (none blocks):
  - Liveness over the *declared* list: use PERSIST buffers and the pinning op (section 5.4).
  - Weight prefetch for `PER_TOKEN` weights is in declared order (`spec.md:866`). If dense trunk weights were
    layer-offloaded, pass p would wait on the mover. Keep the trunk resident (`expert_tiered`).
  - KV streaming stages "the next layer" after each attention layer. A revisit is correct but may stall: run the
    looped model with resident KV first.
  - Routing reports for pass p go to the real layer row (double counts in expert statistics, harmless).
- **R5 Adapter slicing must mirror the container's splits:** uneven GDN head spans (`cfg.k_first/v_first`),
  `qg_span`/`kv_span`/`o_span`, and the shared expert's per-layer block place (`shared_place`, `block_slice`,
  `qwen4exp_fp8.cpp:310-329`). Read them from the declared blocks; do not recompute them. Mind the a|b order (Radiance
  a,b; vLLM b,a).
- **R6 Control vector in passes.** Stock `HcProject` runs after every FFN write in layers 4-44. Default: apply it in
  every pass (stock layer semantics). The reference has no vector. Measure in phase 4.
- **R7 VRAM.** About +0.2-0.3 GiB adapter per card, plus the PERSIST loop buffers (~0.7 GiB at max_tok 8192, less at
  smaller chunks), plus the KV/state growth in section 1. Allocations made outside the pool budget (like cvec) shrink
  the planner's free VRAM; check the fit report.
- **Open (not needed for T ≤ 3):** vLLM's `_effective_max_slot` and LoopCD for ω > 0 (`outlier_guarded_loopcd_hidden`,
  `loop_cd_rms_match`) were not transcribed. ω = 0 is the shipped default.
