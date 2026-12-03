# Review: trainer commit `0d07627` (branch `trainer`)

review-trainer, 2026-12-02. Read from `git archive 0d07627` (extracted to `src/`), not the worktree. References:
`context/SPIKE.md` §4 (the contract math), `out/inputs/plugin.md` §(c), and the scout's clones under
`plan/archive/hy4-loop-report/out/trainer-scout/src/` (loopedqwen-next `loop_math.py`, `model.py`,
`scripts/train_fp8_sft.py`; Strata `layers.py`), plus `radiance-looped-qfn/arch/loop/loop_adapter.{h,cpp}` for the
slot cap.

## Verdict

**The loop math, loss and export are correct.** I found no critical or high-severity bug. An independent golden
implementation (`probe.py`: merged weights per pass, entry and mixer written from SPIKE §4, not from the trainer's
modules) agrees with `LoopRunner` on a random non-zero adapter at T = 1, 2, 3, 5 (max |Δlogit| 0 / 4.8e-6 / 7.6e-7 /
3.9e-5 in fp32, eager and sdpa). Gradients with and without activation checkpointing are bit-identical. The
findings are about the recipe (optimizer, stop mask, retention weight, fixed T), pilot robustness (no mid-run
checkpoint), test coverage, and interface gaps that will bite the Hy4 backend.

Counts: **0 critical, 0 high, 5 medium, 6 low, 4 info.**

Runs (CPU, 8 threads): the commit's tests `5 passed in 1.61 s` (`tests.log`); probes in `probe.log`.

## Checked and correct

| Item | Trainer | Reference | OK |
|---|---|---|---|
| Anchor | output of layers `< core_start` (`model.py:59-63`) | SPIKE: `anchor = h` after the last prelude layer | yes |
| Pass 0 | core with `slots=None` (no LoRA) under `no_grad` (`runner.py:234-238`) | stock pass 0 | yes |
| Entry | `a + tanh(gs)(ns·rms(a) − a) + gm·B·A·[ns‖na]`, fp32, cast to hidden dtype (`adapters.py:55-66`) | SPIKE Entry_p, Strata `layers.py:90-162` | yes |
| Mixer | input `m` = previous pass's **final** core output, same for every layer (`runner.py:246-247`) | SPIKE Mix (Strata). Jason also supports per-layer taps (`model.py:732`); the contract follows Strata | yes |
| Per-pass LoRA | `B·(1+pass_delta[p]+rem_delta[r])·α/r`, column-scaled (`adapters.py:116-120`) | SPIKE fold | yes |
| Slots | `p_idx=min(p−1,T−2)`, `rem=min(T−1−p,T−2)` (`config.py:29-31`) | Q `max_slot = t_max−2`, exported `t_max = T` | yes |
| Coda | LoRA without pass terms on `coda_lora_layers` only when T > 1; readout stock (`runner.py:220-224`) | SPIKE | yes |
| Identity at init | gates, LoRA B zero → exact equality (no rounding: `a + 0`, `x + 0`) | Jason pre-flight | yes |
| KL | `kl_div(student_logp, teacher_logp, log_target)` = KL(teacher‖student), temperature 1, full vocab (`objective.py:55`) | Jason: same direction, τ 1, top-128 + remainder bucket | yes (full vocab is exact, a superset) |
| Teacher | stock T = 1 hidden under `no_grad`, head under `no_grad` (`objective.py:51-52`) | Jason online teacher | yes |
| CE mask | `loss_mask[:,1:]` against logits at `:-1` (`objective.py:78-82`) | data DESIGN.md contract | yes |
| KL positions | all positions incl. prompt | Jason: `kl_mask=None` → all valid labels | yes (matches) |
| Export keys/shapes/dtype | all F32, keys and shapes as plugin.md §(c); sidecar has every listed key (`runner.py:179-200`) | plugin.md §(c) | yes; test checks the full key→shape map |

## Findings (ranked)

### M1. Optimizer is not the recipe: one LR, weight decay on gates and norms, no clipping, no schedule
`cli.py:159` — `AdamW(all adapter tensors, lr, betas=(0.9,0.95))` with the default `weight_decay=0.01`.
Upstream (`train_fp8_sft.py:424-431, 437-440, 487-488`): entry/mixers 1e-4, LoRAs 2.5e-5, **gates ×15 with wd 0**,
separate `clip_grad_norm_(…, 1.0)` for gates and LoRAs, cosine with 15 warm-up steps.
**Failure scenario:** on the 150-step Hy4 pilot the gates (the only thing that opens the loop) move ~15× slower than
upstream, while LoRAs move 4× faster; no clipping means one bad bin (long doc, high KL) can blow the gates. Weight
decay also pulls `norm_*.weight` (init 1) and gates toward 0. Result: a pilot that "trains" but shows little
`loop_gain`, and we can't tell recipe from model.
**Fix:** port `parameter_groups` (gate / entry+mixer / LoRA groups, wd 0 on gates and norm weights), the two
`clip_grad_norm_` calls, `cosine_lr_mult` with warm-up; make them config keys; log both grad norms.

### M2. No intermediate checkpoints
`cli.py:179` saves only after the last step. **Failure:** a crash, OOM or preempted rental at step 140/150 loses the
whole $100 run; also no way to pick an earlier step if late steps regress. **Fix:** `--save-every N` (atomic, as
`save_checkpoint` already is) and keep the last 2; also save on exception/SIGTERM.

### M3. Stop guard runs on every position, including the prompt
`objective.py:56-61` applies the Bernoulli stop KL to all positions; upstream uses `stop_mask=think_mask` (assistant
`<think>…</think>` positions only, `anchor_store.py:62`, `train_fp8_sft.py:477`), and the data contract provides
`teacher_span` (`cli.py:129` validates it, then ignores it). **Failure:** the guard's weight is diluted by prompt
length (a 1,500-token prompt + 200-token answer gives ~12% of the intended weight), and it spends capacity on prompt
positions where the student never generates. **Fix:** build a stop mask from `teacher_span` (or a `think` span
when the data has one) and normalise by its sum, like upstream `st_denom`.

### M4. Retention rows use λ_kl 0.2 instead of 1.0
`objective.py:97` uses `cfg.kl_weight` for every row. Upstream (`train_fp8_sft.py:475`): `lam_kl=1.0 if bucket_kind
== "ret"`. **Failure:** with `ce_mask = 0` the retention signal is 5× weaker relative to the stop term than the
recipe's, so drift on chat retention is less penalised. **Fix:** a `retention_kl_weight` (default 1.0) used when
`ce_mask.sum() == 0`.

### M5. The interface ties export names to module paths and to `nn.Linear`
`runner.py:158-163` (`layer.get_submodule(path)`, `isinstance(base, nn.Linear)`) and `model.py:73-74`.
**Failure on Hy4:** the contract names `mlp.routed_expert_down_proj`, `mlp.routed_expert_up_proj` are not HF module
paths (PR 50903 calls them latent-in/out); the router `mlp.gate` and FP8 linears (`FineGrainedFP8` / custom autograd
wrappers) are not `nn.Linear`; the router delta goes on logits "before sigmoid and bias". The constructor will raise
`TypeError` or wrap the wrong module. **Fix:** `lora_targets(index)` returns `(export_name, module_path)` pairs and
the runner wraps any module exposing `in_features/out_features` and a `forward(x)`; give the router its own hook.

### L1. Training uses one fixed T; upstream samples T ∈ {2,3} per step
`config.py:9`, `runner.py:231`. With `T=3`, the T = 2 slot combination (pass 1 → `rem_idx 0`) is never trained, yet
the plugin will serve T = 2 with it. `T` also doubles as the export `t_max`. **Fix:** `train_passes: [2,3]` sampled per
step, `t_max = max(train_passes)` for both the slot cap and the export.

### L2. Entry and mixers run outside the activation checkpoint
`runner.py:245-248`: each mixer saves several fp32 `[L, D]` tensors (x, norm(m), delta). *Estimate* for Hy4
(D = 12,288, 2k tokens, 10 core layers, T = 3): ~0.3 GB per mixer per pass → ~6 GB; ~24 GB at 8k-token microbatches
(which the MoE wants). Upstream checkpoints the mixer too. **Fix:** checkpoint `mixer + layer` as one unit.

### L3. Teacher head is recomputed in the backward pass
`objective.py:88-90` checkpoints `_score_chunk`, which includes the teacher `head` under `no_grad`; recomputation
runs it again. ~+33% head FLOPs (vocab 151,936 / Hy4 ~120k). **Fix:** compute the teacher log-softmax outside the
checkpoint per chunk, or port upstream's `_WeightedChunkedHeadFn` (manual grad, one pass). Also raise the default
`head_chunk_size` from 64 (32 Python iterations per 2k row) to ~1,024 on GPU.

### L4. Tests: "receives gradients" means "not None"; the only golden is identity at init
`tests/test_trainer.py:64-69` asserts `grad is not None`; at init `lora_a`, `mix_a`, `pass_delta`, `rem_delta` have
exactly zero grads, and base parameters have `requires_grad=False`, so their `None` grad is by construction. Identity
tests (`:38-49`) cannot detect a wrong slot index, wrong mixer input, or LoRA on the wrong pass, because every gate is
zero. **Fix:** add a random-adapter golden test like `probe.py` (merged-weight reference from the spec, T = 2, 3, and
T > t_max), and assert non-zero grads after one optimizer step on a random adapter.

### L5. Real-weight paths not covered by tests
The tiny model uses the default (eager) attention; `from_pretrained` uses sdpa with a `None` mask. bf16 is tested
forward-only, never backward. `probe.py` shows sdpa fp32 forward and ckpt grads are correct. **Fix:** parametrize the
gradient test over `attn_implementation ∈ {eager, sdpa}` and `dtype ∈ {fp32, bf16}` (bf16: loss finite, grads finite).

### L6. Stop ids for Qwen2.5 cover only `<|im_end|>`
`configs/qwen2.5-0.5b-t*.json` `stop_ids: [151645]`; `<|endoftext|>` (151643) is also an EOS for Qwen2.5-Instruct
(`generation_config.json`). Minor for the smoke; read the ids from `generation_config.eos_token_id`.

### I1. Train/serve precision gap
Training applies LoRA, entry and mixer in fp32 with F32 A/B; the plugin folds and rounds A and `B_eff` to bf16. Small,
but golden vectors for the plugin need a bf16-aware tolerance.

### I2. Engram "anchor" rule is not pinned by the interface
`DecoderBackend.prelude` returns the anchor before layer `core_start`; for Hy4 with the Engram at layer 11 = core
entry, "added once" must mean the Engram is folded into the anchor (so passes ≥ 1, which restart from the gated
anchor, see it) and `run_layer(11, …)` must not add it again at any pass. The interface allows this but nothing
states or tests it. Add a docstring and a Hy4-backend test.

### I3. Batch of one row, no packing or accumulation
`cli.py:164-166`. Fine for the smoke; the pilot plan (49k tokens/step upstream) needs packing with `cu_seqlens` or
grad accumulation. `ce` normalisation is token-weighted per batch (`objective.py:94`), which equals per-doc only at
batch 1.

### I4. Sidecar is written before the safetensors
`artifacts.py:76-77`: a crash between the two `replace` calls leaves a new `.json` beside an old `.safetensors`;
`_restore`'s config check would catch it on load in the trainer, but the plugin would not. Write the tensors first,
or stage both and replace the sidecar last.

## Files
- `REVIEW.md` (this), `tests.log` (commit tests), `probe.py` / `probe.log` (golden, sdpa, ckpt-grad probes),
  `src/` (the archived commit), `.venv/` and `.cache/` (torch 2.15, transformers 4.57.6; deletable).
