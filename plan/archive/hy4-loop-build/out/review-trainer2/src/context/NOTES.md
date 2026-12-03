# Phase 1 reference: notes (subagent `ref`, 2026-12-02)

Files: `loop_ref.py` (the reference), `make_golden.py` (writes `golden/`), `test_loop_ref.py` (19 tests, all pass),
`STRATA-CVEC.md` (where Strata applies the control vector). Run with the local venv (numpy 2.5.5, Python 3.13):

    .venv/bin/python -I -m pytest -q -p no:cacheprovider test_loop_ref.py
    .venv/bin/python -I make_golden.py          # regenerates golden/ deterministically (about 1 s)

Sources read: Strata `feat/looped-qwen4exp` @ `aebf1cfa9b40`. vLLM plugin: `vllm_looped_qwen38/vllm_looped_qwen38/`
`layers.py`, `modeling_looped_qwen4_exp.py`, `modeling_looped_qwen3_5.py` (config + `_effective_max_slot`),
`loop_guards.py`. Strata engine: `engine/src/kernels/cuda/loop_adapter.cu`, `engine/include/strata/kernels/loop_adapter.hpp`.
Adapter: `SERVE/models/hf/alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`, HF rev `6dd1db3e`, sha256
`021b46c8...d21230602` (checked against the HF LFS hash). It has 863 F32 tensors: 854 loop tensors + 9 `dflash_bridges`,
which are ignored. `rms_norm_eps` in the IQR-V4 container is 1e-6 (`rad-info`), which matches SPIKE.

## SPIKE.md section 4 vs the vLLM code (vLLM wins; the reference follows vLLM)

1. **Slot clamp for T >= 4 (real difference).** SPIKE says to use Strata's rule `max_slot = t_max - 2 = 1`.
   vLLM's `_effective_max_slot` (`modeling_looped_qwen3_5.py:133-142`) reads `t_max` from the JSON (`null` here),
   which gives `None`: indices are clamped only to `n_slots - 1 = 6`. At T=4, pass 1 has `rem_idx = 2`: vLLM uses
   slot 2, while Strata uses slot 1. For T <= 3 the two rules agree. The reference default is vLLM
   (`max_slot=None`), and `loop_ref.STRATA_MAX_SLOT = 1` reproduces Strata. The T=4 goldens use the vLLM rule.
2. **Projection-LoRA intermediate precision.** vLLM runs with `fp32_lora_eval = false` (from the JSON).
   `SlicedLoRALinear` computes `(x @ A_bf16) @ B_bf16` as torch bf16 matmuls, so `t` is rounded to bf16, the delta is
   rounded to bf16, and `out + delta` is a bf16 add. SPIKE says the projection LoRAs "match vLLM's bf16 folding".
   The folding does match (`A` and `B_eff` are rounded to bf16 after the fold). The lora_shrink/expand path keeps
   `t` in f32 and so is *more* exact than vLLM. The goldens carry both `delta_f32` and `delta_vllm_bf16`.
3. **T default.** The JSON says `num_passes: 4`, which is the training value. vLLM ignores it: T comes from
   `VLLM_LOOPED_NUM_PASSES` or an hf-override, with a default of 3 (`modeling_looped_qwen3_5.py:240-246`). SPIKE's
   plugin default is T=2, which is what the model card runs (`--loop-passes 2`). This is not a math difference, but
   the port must not read T from the JSON.
4. **LoopCD defaults (matters for T=3).** SPIKE treats omega = 0 as the only case. The card also benchmarks
   **T=3 + LoopCD omega=0.15**. If the JSON lacks `loop_cd_omega`, vLLM defaults omega to 0.15 when T >= 3; this
   JSON sets 0.0, so the default path is identity. For omega != 0, `core_exit()` implements the default path:
   `h = m + omega*(m - m_ref)` with `m_ref` = the state *before the last pass* (`loop_cd_ref "prev"`; m0 when T=2).
   It is then RMS-matched to `m` **per row over all 10240 values (not per stream)**. Two vLLM extras are not
   transcribed: the outlier mask (`loop_cd_outlier_thresh`, default 0 = off) and the thinking-token gate (omega
   applies only inside `<think>` when the think token ids are configured).
5. **Riccati guard (missing from SPIKE).** `forward` damps the pass output with `riccati_damp_step` for p >= 3
   when `riccati_rho_guard > 0` (`modeling_looped_qwen4_exp.py:933`). The default is 0.0, the JSON has no key, and the
   env var is `VLLM_LOOPED_RICCATI_RHO_GUARD`, so it is off. Not implemented.
6. **Other modes (missing from SPIKE).** `residual_refine` (gate `residual_gates.{slot}`) and `anchor_reset` exist
   in vLLM. This checkpoint is `gated_workspace`, so neither is implemented.
7. **Adapter key names.** Core LoRA keys are `core_steps.{i}.layer.<module>`; coda keys are `coda.{j}.<module>`,
   with no `.layer` (`load_loop_adapters`). Modules are `linear_attn.in_proj_{qkv,z,a,b}`, `linear_attn.out_proj`,
   `self_attn.{q,k,v,o}_proj`, `mlp.gate` and `mlp.shared_expert.{gate,up,down}_proj`. QSA layers are core steps
   3, 7, 11, 15 (layers 19, 23, 27, 31) and coda 3, 7 (layers 35, 39). Coda folds use gate = 1 (`per_pass=False`).
8. **vLLM is TP=1 only** (it raises otherwise). Nothing in vLLM covers per-rank slicing. The reference works on
   full (TP=1) shapes, so the port slices `A` columns and `B` rows per rank itself (SPIKE R5).

Points where SPIKE and vLLM agree, all checked:
- Gains are `w`, not `1 + w`.
- The grouped-norm eps and the `rms_per_stream` eps are both 1e-6.
- `gs = tanh(g_state_base + pass + rem)`; `gm` has no tanh.
- `s_hat = ns * rms_per_stream(anchor)`.
- `cat = [ns | na]`.
- The mixer uses the previous pass's final output `m` for all 16 steps.
- `out = x + dk*x + g*delta`.
- `B_eff = B * (gate * alpha/r)` with alpha/r = 2.0.
- `p_idx = p - 1`, `rem_idx = T - 1 - p`.
- T=1 is exact stock.
- Every module boundary rounds to bf16.
- vLLM's `in_proj_ba` is `[b|a]`, while Radiance's is `[a|b]`. This does not matter here because the adapter is
  per module.
- The control vector is absent from vLLM. Strata applies it on **every pass**, after the FFN write of each covered
  layer (`STRATA-CVEC.md`), which supports SPIKE R6's default.

## Golden vectors (`golden/`, 20.6 MiB, 72 cases, 288 files)

- **Index.** `golden/manifest.json` has `format 1`, `seed 20261202`, `rows 4`, the adapter path, revision and
  sha256, and `cases[]`. Each case records its `name`, `kind` and parameters (`T`, `p`, `p_slot`, `r_slot`, `step`,
  `layer`, `key_prefix`, `in`, `out`, `rank`, `scale`) and `inputs` (file paths). Entry, mixer and glue cases also
  record `port_vs_bf16` error stats. `files{}` maps each path to its shape and the first 16 hex characters of the
  file's sha256.
- **File format.** Every file is a NumPy `.npy`, dtype `<f4`, C-order. Parse it with any .npy reader: the 6-byte
  magic `\x93NUMPY`, version bytes 1 0, a uint16 LE header length, a Python-dict header, then raw little-endian floats. Values marked bf16
  are exactly representable in bf16, so `(uint16)(bits >> 16)` gives the bf16 bits losslessly.
- **Shared inputs** (`golden/inputs/`, all bf16 values):
  - `anchor`, `m_prev`, `x` are `[4, 10240]`, with per-stream scales 0.5/1/2/4 and 8 outlier channels at x20.
  - `lora_x_{2560,6144,640}` are `[4, in]`.
- **`entry_T{T}_p{p}/`** (T, p in (2,1) (3,1) (3,2) (4,1) (4,2) (4,3)):
  - `gs`, `gm` `[D]`: the folded gate vectors, so a fold can be checked on its own.
  - `out_f32`: vLLM math with fp32 weights, before the cast.
  - `out_bf16 = bf16(out_f32)`: **the truth**.
  - `out_port`: SPIKE section 5's GPU dataflow (bf16 `cat`, bf16 A/B, bf16 `h`), for calibrating tolerances.
- **`mixer_i{0,7,15}_T{T}_p{p}/`** (T, p in (2,1) (3,1) (3,2) (4,3)):
  - `g`, `dk` `[D]`.
  - `out_f32`, `out_bf16` (the truth).
  - `out_port`: `u = bf16(gn(m;1))`, `A' = bf16(mix_a*w)`, `h = bf16(x*(1+dk))`, `h = bf16(h + g*expand)`.
- **`lora_{core0,core3,coda0,coda3}_<module>[_T{T}_p{p}]/`** (core at (2,1) and (3,2); coda has no pass):
  - `gate` `[16]`.
  - `b_eff` `[out, 16]` (bf16 values; only for T=2 and coda; A is just `bf16(lora_a)`).
  - `delta_f32` `[4, out]` = `(x @ A^T) @ B_eff^T` with an f32 `t` (what lora_shrink/expand should give).
  - `delta_vllm_bf16`: the same with `t` and delta rounded to bf16 (vLLM).
  - B rows are in HF order: qkv is `[q 2048 | k 2048 | v 6144]`; q_proj is 24 heads x `(q 256 | gate 256)`.
- **`loop_glue_T{2,3}/`**: the whole core loop with the decoder layers replaced by identity. The input is
  anchor plus `m0 = inputs/m_prev`; this runs entry -> 16 x mixer per pass. `out_bf16` is the truth; `out_port`
  is the SPIKE dataflow. This tests the pass and step indexing and the "m_prev fixed within a pass" rule without
  any layer. It needs a test hook in the plugin that skips the layers.
- **`core_exit_omega0.15/`**: `out_f32` for `m_last = inputs/x`, `m_ref = inputs/m_prev`. This is for the optional
  T=3 LoopCD mode only.

**Suggested tolerances for phase 2** (measured as `port_vs_bf16` in the manifest):
- With the SPIKE dataflow, entry and mixer differ from the truth by at most 0.0625-0.25 absolute. That is
  4.7e-4 to 1.7e-3 of the row max, about 1-2 bf16 ulps, with a mean of about 5e-4.
- The 16-step glue reaches a max of 0.25 (1.7e-3 of the row max) and a mean of 5e-3.
- Test against `out_port` with about 1 ulp, and against `out_bf16` with `max|d| <= 2^-8 * rowmax`.
- For LoRA, compare `delta_f32` at rtol ~1e-2, since the WMMA accumulation order differs.
