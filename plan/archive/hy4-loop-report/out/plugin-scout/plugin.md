# Serving plugin work: a looped `hyv4flash` for the IQR-V4 u3 container

Subagent `plugin-scout`, plan `hy4-loop-report`, 2026-12-02. Lane `cpu` only. Read: FEASIBILITY.md sections 1, 2, 4;
SPIKE.md sections 3-6; keptn's source at tag `exl3-2.4.1-r3.1` (shallow clone in the session scratchpad); the code of
`LAB/Projects/radiance-looped-qfn` and its PORT.md (read only); `rad-info` metadata of the u3 container (0.05 s).
Nothing was built, loaded, served or downloaded. All effort and time figures are **estimates**; the arithmetic is shown.

Labels: **K** = keptn source, `codeberg.org/keptn42/radiance-exl3-oot` tag `exl3-2.4.1-r3.1`; **Q** = the looped
Qwen port `LAB/Projects/radiance-looped-qfn`.

## (a) Current state of keptn's plugin

| | Local copy `LAB/Projects/radiance-exl3-oot` | Codeberg, read 2026-12-02 |
|---|---|---|
| What | **Binary release r1 only**, not a git checkout (`pkg/`, `dl/…r1…tar.gz` 41.8 MB, `home/`, `runs/`). `git log` fails: no repo. | Source repo. `HEAD` = tag `exl3-2.4.1-r3.1` = commit **`09d77fc`** (2026-12-02, "tools: separate RADIANCE_STOCK_KERNELS override in verify_oot.sh"). Tags r1 (12-01), r2, r3, r3.1 (all 12-02). |
| Release asset | r1 tarball | r3.1 tarball **50.6 MB** (`radiance-exl3-oot-exl3-2.4.1-r3.1-linux-x86_64-gfx1201.tar.gz` + `.sha256`), from the Codeberg releases API |
| Targets | Radiance **v2.4.1, plugin ABI 46**, unmodified stock binary, own `RADIANCE_HOME` | same: `CMakeLists.txt:17` `find_package(radiance 46 REQUIRED)`, builds against an installed v2.4.x SDK prefix |

r3.1 matters for us: it fixes schema clashes with stock 2.4.1 `libr4d` (CHANGELOG "Issue #1": a stray operand in
`router_sigmoid_topk_scatter` and `rmsnorm_had_quant_i8g`). r1 (the local copy) predates that fix. **Pin r3.1.**

### Does it serve the IQR-V4 u3 container? Still unverified by a run; the source now says "very likely"

New evidence from the r3.1 source, beyond FEASIBILITY section 1:
- **The mixed expert recipe of u3 has an explicit path.** u3 is an IQR trellis gate_up (format 11) behind a w4nl64
  codebook down. K `common/exl3_arch/rad_block_moe_q_exl3.h:947` (`mixed_codebook_down = a8f && want == 11 && i == 1`)
  and `:1272` (`down_codebook_fp8 = a8 && fmt[0] == 11 && (fmt[1] == 7 || fmt[1] == 12)`) accept exactly that pair;
  K `hyv4flash_moe.h:226-229` comments "a codebook down projection behind a trellis gate_up".
- **Every other u3 tensor form is in the plugin's accepted list** (K `hyv4flash.cpp:28-36`): `rad-info -v` on u3 shows
  `token_embd` bf16 (a quantised embedding would be refused), `output` int8 rows (`i8*bf16[1x128]`, accepted), trunk
  u5 trellis / int8 (accepted), Engram E4M3 rows (accepted), DFly2 int8 rotated.
- The IQR kernels are still in `plugins/libr4d_hy4flash/` at r3.1 (`r4d_moe_iqr.hip`, `r4d_gemm_iqr*.hip`,
  `r4d_iqr_layout.cpp`), and `lora_shrink` / `lora_expand` / `lora_expand_mm` schemas are there (`r4d_rows.cpp:4531-4540`).

Evidence against or open:
- keptn's README and model cards still claim EXL3-V3 only; no published run on an IQR file.
- **keptn plans to delete the IQR code.** `docs/CLEANUP_AND_OWNERSHIP.md` "Phase A" drops `r4d_moe_iqr.hip`,
  `r4d_gemm_iqr.hip` from `libr4d_hy4flash`, and step 3 of section 2 strips "IQ8R/IQR-only branches" from the
  plugin. After that, u3 depends on stock `libr4d` carrying the same kernels (12 units are byte-identical to stock,
  including `r4d_gemm_iqr_p1..p3`; whether stock has the MoE IQR kernel is not checked). Our fork must vendor r3.1.
- The u3 card names Code000's engine as required (`SERVE/.../hy4-flash-iqr-v4/README.md:33`).
- Whether `ngram-placement: disk` (r3) reads u3's Engram rows (it adds per-row `RowScale`; stock is scalar only) is
  unknown. Without it, u3 at TP2 needs about 60 GiB of host RAM for Engram on top of tiered experts (121 GiB total).

Verdict: **G0 is still required**, but it can run on the r3.1 release binary with no build (below).

## (b) Work breakdown

Calibration from Q (measured, `wc -l`): the whole looped-Qwen serving port is about 3,000 lines: plugin diff 162
lines, block-header hooks 54, `loop_adapter.{h,cpp}` 544, `loop_qwen4exp.{h,inc.h}` 783, `loop_hook.h` 48, `loopk`
kernel library 473, tests 1,123, tools 47. Its phases 0-2 (spike, Python reference, port to "gate 2 passed") were done
by agents within about one day. Hy4 is harder (iHC junctions, MLA fusions, indexer, Engram, MoE fusions), so the
estimates below take Q's pace and multiply by about 1.5-2.

Lanes: **cpu** = desk; **heavy** = builds and CPU test suites (one at a time on the machine); **gpu** = cards.
Build times for keptn's code are not measured anywhere; they are estimates.

### G0: does stock 2.4.1 + keptn r3.1 serve u3 (gate for everything)

| # | Step | Lane | Lines | Time (est.) |
|---|---|---|---|---|
| G0.1 | Download the r3.1 release tarball (50.6 MB), check sha256, unpack into the new project; home = `RADIANCE_HOME=<oot>:<stock>`; YAML from K `examples/hy4-flash-tp2.yaml` (text only: `mm-max-patches: 0`, keptn's chat template), pointing at u3 | cpu | ~40 YAML | 1 h |
| G0.2 | `rad-info --plugins --home <oot>:<stock>`: `hyv4flash @ (unquantised)` registers and wins the claim; `rad-schemas` diff against stock kernels (K `tools/verify_oot.sh` does both) | cpu | 0 | 10 min |
| G0.3 | Load u3 at **TP2**, drafter off, `ngram-placement: ram`; 5 greedy prompts; decode tok/s at 1 and 8 clients; stop the server | gpu | 0 | 25-35 min (load 156-348 s each, keptn's CHANGELOG) |
| G0.4 | The same with `ngram-placement: disk` (host-RAM fit) and with DFly2 on (draft acceptance baseline) | gpu | 0 | 15-25 min |
| G0.5 | Correctness: compare the greedy text with Code000's fork on the same prompts (ask the `RadianceHy4Flash` project for its outputs instead of rebuilding the fork), or rerun keptn's KL harness against `kl-stats.md` (u3: KL mean 0.0384, top-1 94.53 % at TP4) if the bf16 reference logits exist locally | gpu / cpu | 0 | 0-20 min |

**G0 total: about 0.5 agent-day, no heavy build, about 45-75 min of GPU lane** (sum of G0.3-G0.5).
Pass: loads, coherent, greedy equal to the fork or KL within about 10 % of `kl-stats.md`. Fail: fall back to forking
inside Code000's engine (FEASIBILITY section 1, fallback (a)); this breakdown then grows by one engine build.

### Path A: untrained repeat + damping (no adapter file)

Project: new `LAB/Projects/radiance-looped-hy4` (r3.1 source of `plugins/hyv4flash_exl3` + `common/exl3_arch` + CMake;
the r3.1 release's `libr4d_hy4flash.so` and `exl3i.so` used as binaries, so the 74,000-line HIP kernel library is
**not** rebuilt; only `hyv4flash.so` and a small loop kernel library are).

| # | Step | Lines (est.) | Reuse from Q |
|---|---|---|---|
| A0 | Project scaffold: CMake for `hyv4flash.so` only + loop kernels, `tools/make_home.sh` | ~80 | Q's layout, `make_home.sh`, CMake against the stock SDK |
| A1 | Virtual layers `VL(p,l) = 64 + (p-1)*32 + (l - core_start)` in the four per-pass groups (`kv_latent_sparse`, `kv_latent_sliding`, `kv_index_keys`, `kv_index_tail`; not `kv_engram_tokens`); copies of `Attn` / `Indexer` with `layer = VL`; check `m.cut.groups` (K `hyv4flash.cpp:1276`) | ~150 | the scheme as is (Q `loop_qwen4exp.inc.h`) |
| A2 | Step: after the core, re-issue core layers for passes 1..T-1; `tail 0` junctions at the loop boundaries; keep `anchor` / `m_prev` copies of `tr.h` [T, 12288]; force off pipelined prefill, last-layer tail compaction, KV streaming and DFly2 when T ≥ 2 | ~250 | the PERSIST buffers and the liveness pin op |
| A3 | Damping on each repeated block's write, `h ← h_in + λ·(h_block − h_in)` ("block mode") or per layer ("layer mode", each core layer repeated in place) | ~60 host + ~40 HIP | `loopk` library and its launch pattern (`loop_scale_cols` + a new `loop_lerp`) |
| A4 | MoE routing option: `fresh` (router re-runs each pass) or `reuse` (pass 0's ids and weights kept in PERSIST [max_tok, 16] buffers; router skipped in later passes) | ~100 | - |
| A5 | Options by env: `RADIANCE_LOOP_{CORE,PASSES,DAMP,MODE,ROUTE,ENGRAM}`; Engram rule `pass0`/`every` (needed only if an Engram layer is inside the core; see risks.md R2) | ~70 | Q's env pattern |
| A6 | Optional: read `λ` from a small device buffer refreshed from a file between steps, so damping sweeps need no restart | ~60 | - |
| A7 | CPU graph tests: T=1 / no loop = the keptn program (declared-graph and issue-trace hashes, TP1/2/4); T=2/3 lint clean; VL bindings counted; a `loop_lerp` kernel unit test | ~400 | Q `tests/loop_graph_test.cpp` (376 lines) and its fake container with IQR-V4 encodings |

**A total: ~1,100 lines (about 700 without tests); 2-3 agent-days.**
Heavy lane: one first build of `hyv4flash.so` + loop kernels (est. 5-10 min, 7,400 + 2,650 lines of host C++),
then ~6 incremental builds of 2-5 min and graph-test runs of seconds (Q's took 4 s): **about 30-45 min total.**
GPU lane:
- A-gate (about 60 min): T=1 greedy bit-identical to unmodified keptn r3.1 at TP2 (2 loads); T=2 coherent on 5
  prompts; tok/s at T=1 and T=2 with `route=fresh` and `route=reuse`.
- Sweep (about 5.5 h; FEASIBILITY section 3a said about 5 h): 24 configurations (cores {11-20, 14-21, 14-25, 21-30} ×
  damping {1.0, 0.5} × mode/route {block-fresh, block-reuse, layer-reuse}) × about 9 min each (load 3-6 + probes 4-6)
  = 216 min, plus a stock T=1 baseline and a shortlist of 4-6 re-measured on larger paired sets at about 20 min each
  = 80-120 min. **A6 cuts restarts from 24 to 8 and saves about 1-1.5 h.**
- **A GPU total: about 6-6.5 h** (60 + 300-340 min).

### Path B: serving a trained adapter (on top of A)

| # | Step | Lines (est.) | Reuse from Q |
|---|---|---|---|
| B1 | Adapter loader: mmap safetensors, JSON sidecar, per-pass folds, stacking, rank slicing | ~40 changed | **`arch/loop/loop_adapter.{h,cpp}` verbatim (544 lines)** if the trainer keeps the key scheme in (c); add the Hy4 config fields and width checks |
| B2 | Entry and mixers at D = 4 × 3072 = 12,288 | ~20 changed | **`kernels/loopk/*` (473 lines)**: `loop_entry_pre`, `loop_mix_norm`, `loop_scale_cols` take the stream count and width as parameters |
| B3 | Hy4 hook glue (the analog of `loop_qwen4exp.inc.h`): per-layer LoRA sites, stacked shrinks over a shared input, zero-padded stacked B, row-parallel deltas into per-rank partials before the all-reduce; spans read from the declared blocks (heads per rank, shared-expert width split) | ~800 | structure and helpers of Q's glue (783 lines); the site list is new (below) |
| B4 | Block hooks and per-layer "no fusion" switches in K `hyv4flash_attn.h` (q_a, kv_a, linear_gate, q_b; `FOLD_QROPE`, `FUSE_EXPAND_QUANT` off on looped layers), `hyv4flash_moe.h` and `rad_block_moe_q_exl3.h` (`router_fuse`, `decl_gated_fold_iqr`, `FUSE_GATHER_Q8` off), `hyv4flash_common.h` (junction `tail 0` in front of every mixed layer) | ~250 | Q `loop_hook.h` (48 lines) as the hook type |
| B5 | Entry after the prelude, mixer in front of each core layer, coda LoRAs (no pass terms) | ~150 | Q's step code |
| B6 | Tests: module tests on the GPU against goldens at Hy4 shapes (entry, mixer, every LoRA site at TP1/TP2 spans); graph tests extended for the hooks; **zero-adapter gate**: a file with zero B's and zero gates must give exactly the T=1 program's tokens at T=2 | ~650 | Q `tests/loop_module_test.cpp` (747 lines), Q's Python reference math (model-agnostic) for new goldens at D = 12,288 |

Sites (HF names, `model.layers.<l>.`): attention input `tr.xn` → `self_attn.q_a_proj`, `self_attn.kv_a_proj_with_mqa`,
`self_attn.linear_gate` (one stacked shrink); `aw.qa` → `self_attn.q_b_proj`; `aw.ag` → `self_attn.o_proj`
(row-parallel); FFN input `tr.xn` → `mlp.gate` (router), `mlp.shared_experts.gate_proj`, `mlp.shared_experts.up_proj`,
`mlp.routed_expert_down_proj` (one stacked shrink); `mw.sff` → `mlp.shared_experts.down_proj` (row-parallel); routed
latent sum → `mlp.routed_expert_up_proj` (row-parallel). `kv_b_proj` is excluded (absorbed in the MLA path).

**B-serving total: ~1,900 new or changed lines, ~1,000 reused verbatim; 3-5 agent-days after A.**
It can be built and fully tested **before** a trained adapter exists, with a synthetic file in the format below.
Heavy lane: ~8-10 incremental builds, **about 45-60 min total**.
GPU lane:
- Module tests: 3 runs × about 5 min = 15 min.
- Zero-adapter gate at TP2 (T=1 and T=2 must give the same tokens): about 20 min.
- Per-layer check with a synthetic adapter (dump pass-1 hidden states of the core, compare with the reference loop
  modules on CPU): about 45 min.
- With the trained adapter: coherent T=2/T=3, tok/s, paired probes T=1 vs T=2 and BetterBench: about 3-4 h.
- **B GPU total: about 1.5 h before training, 3-4 h after.**

### Summary

| | Agent-days | Lines (new or changed) | Heavy lane | GPU lane |
|---|---|---|---|---|
| G0 | 0.5 | ~40 (YAML) | none (release binary) | 45-75 min |
| A | 2-3 | ~1,100 incl. tests | 30-45 min | ~60 min gate + ~5.5 h sweep |
| B-serving | 3-5 after A | ~1,900 (+~1,000 reused from Q) | 45-60 min | ~90 min before training; 3-4 h evals after |

What does **not** carry over from Q: the forked stock block headers (`rad_block_gdn_q.h`, `rad_block_attn_gated_q.h`,
`rad_block_moe_q.h`). Hy4's blocks are keptn's own `Attn`, `Indexer`, `Ffn`, `Junction`, plus `MoeQEXL3`.

## (c) Adapter file format (trainer ↔ plugin contract)

The point: reuse Q's `loop_adapter` loader unchanged by keeping alesha-pro's / Strata's key scheme (the one Q reads
from `Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`). Only widths and module names change.

**Files.** `<stem>.safetensors` + sidecar `<stem>.json` in the same folder (default `ckpt_final.*`). The plugin finds
them by `RADIANCE_LOOP_ADAPTER=<path to .safetensors>`.

**Dtypes.** **Every tensor F32**, little-endian. Q's loader skips any non-F32 tensor (`loop_adapter.cpp:201`). The
plugin rounds to bf16 itself after folding.

**Constants.** H = 3072, hc = 4, **D = 12,288**; r = `lora_rank` (16); R_e = `entry_rank`, R_m = `mixer_rank` (128);
S = number of slots (7, as Q; any S ≥ 2 works). Layers are the real 0-based Radiance layer ids; `i` = core index
(layer `core_start + i`), `j` = coda index (layer `core_end + j`).

**Sidecar JSON** (key `loop_config`): `core_start`, `core_end` (exclusive), `lora_rank`, `lora_alpha`, `mixer_rank`,
`entry_rank`, `coda_lora_layers`, `per_pass_conditioning`, `mode` (`"gated_workspace"`), `loop_cd_omega` (0), `t_max`.
Hy4 additions: `arch: "hyv4flash"`, `hidden_size: 3072`, `hc_mult: 4`, `norm_eps: 1e-6` (the adapter's own grouped
RMSNorm, gain `w` not `1+w`), `engram_rule` (`"anchor"` if no Engram layer is inside the core, else `"pass0"` or
`"every"`), `route_rule: "fresh"`, `base` (HF repo and revision the trainer used).

**Tensors.**

| Key | Shape |
|---|---|
| `workspace_entry.entry_a` | [R_e, 2D] = [128, 24576] |
| `workspace_entry.entry_b` | [D, R_e] = [12288, 128] |
| `workspace_entry.norm_s.weight`, `workspace_entry.norm_a.weight` | [D] |
| `workspace_entry.g_state_base`, `workspace_entry.g_mix_base` | [D] |
| `workspace_entry.g_state_pass`, `…g_state_rem`, `…g_mix_pass`, `…g_mix_rem` | [S, D] |
| `core_steps.<i>.mixer.mix_a` | [R_m, D] = [128, 12288] |
| `core_steps.<i>.mixer.mix_b` | [D, R_m] |
| `core_steps.<i>.mixer.norm.weight`, `…gamma`, `…delta_kappa` | [D] |
| `core_steps.<i>.mixer.gamma_pass`, `…gamma_rem`, `…dkappa_pass`, `…dkappa_rem` | [S, D] |
| `core_steps.<i>.layer.<module>.lora_a` | [r, in] |
| `core_steps.<i>.layer.<module>.lora_b` | [out, r] |
| `core_steps.<i>.layer.<module>.pass_delta`, `….rem_delta` | [S, r] |
| `coda.<j>.<module>.lora_a`, `….lora_b` | as above (no pass terms) |

LoRA modules and shapes (in → out; sparse layers have 32 heads, sliding 64; qk head 256 = nope 192 + rope 64;
v head 256):

| `<module>` | in | out, sparse / sliding | Output row layout (HF) |
|---|---|---|---|
| `self_attn.q_a_proj` | 3072 | 1024 | before `q_a_layernorm` |
| `self_attn.kv_a_proj_with_mqa` | 3072 | 576 | [latent 512 \| rope key 64], before norm and rotary |
| `self_attn.linear_gate` | 3072 | 8192 / 16384 | [heads × 256] |
| `self_attn.q_b_proj` | 1024 | 8192 / 16384 | [heads × (nope 192 \| rope 64)], before rotary |
| `self_attn.o_proj` | 8192 / 16384 | 3072 | input [heads × 256] (row-parallel) |
| `mlp.gate` (router) | 3072 | 512 | expert order; delta on logits before sigmoid and bias |
| `mlp.shared_experts.gate_proj`, `….up_proj` | 3072 | 1536 | |
| `mlp.shared_experts.down_proj` | 1536 | 3072 | (row-parallel) |
| `mlp.routed_expert_down_proj` (latent_in) | 3072 | 1536 | |
| `mlp.routed_expert_up_proj` (latent_out) | 1536 | 3072 | input = routed sum (row-parallel) |

Layer 0 (dense FFN) and `kv_b_proj` take no LoRA. A missing module is allowed (Q stacks zero rows for it).

Math: unchanged from SPIKE.md section 4 (slot indices, `B_eff = B · (1 + pass_delta + rem_delta) · alpha/r`, entry,
mixer), with D = 12,288 and eps 1e-6.

Size (core 14-25 = 9 sliding + 3 sparse, coda 26-33 = 6 sliding + 2 sparse, S = 7):
- LoRA a layer: sliding 1,451,008 params, sparse 1,057,792 (sum of r × (in + out) over the 11 modules).
- Core LoRA 16.2M + coda 10.8M + mixers 12 × 3.53M = 42.3M + entry 5.1M = **about 74M params, about 0.3 GB as F32**.
- On card: bf16 after folding, about 0.15-0.3 GiB per card, plus PERSIST loop buffers ~1 GiB at `max_tok` 8192
  (scale with `max_tok`).

Shared tests for both sides: a **zero adapter** (all B, gates and mixer weights zero) must reproduce T=1 exactly at
any T; a small **random adapter** plus golden vectors from the trainer's PyTorch modules checks the slicing and folds.
