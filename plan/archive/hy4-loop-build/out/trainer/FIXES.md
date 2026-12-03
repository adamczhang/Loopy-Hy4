# Stage 1 review fix pass

Applied on top of Stage 2, commit `ef82bf8`. The serving tensor names,
dtype, shapes and sidecar schema follow the existing plugin contract.

| Finding | Disposition |
| --- | --- |
| M1 | AdamW groups for gates and norm gains, entry/mixer matrices, and LoRA A/B. Defaults are 15× the base LR for gates without decay, 1e-4 for entry/mixer matrices, and 2.5e-5 for A/B. Separate clipping and logged norms. The schedule uses 15 warm-up steps, then cosine to a 0.1 floor. |
| M2 | Atomic intermediate checkpoints every 25 steps by default, with a JSON setting and CLI override. Under the same total step horizon, data and config, resume reproduces the uninterrupted step. The reader also remaps single-group AdamW state from Stage 1 and 2 checkpoints when the adapter metadata matches. |
| M3 | The stop KL is normalized by masked assistant think positions. Hy4 uses the pinned tokenizer's IDs 120029/120030 for opening/closing and scores the predictor before the closing marker. Direct rows or rows without a reliable span receive zero stop loss. An explicit predictor-aligned `think_mask` is also supported. |
| M4 | Retention KL defaults to 1.0 per row even in a batch shared with supervised rows. |
| M5 | The runner accepts tensor projections declaring feature widths and supports parameter-based, buffer-based, or backend-default device placement. Export names can alias module paths. Stage 2's router delta already attaches to score projection before sigmoid and bias. Hy4 dequantizes non-expert FP8 linears at load, and the packed routed experts remain frozen behind the latent in/out LoRA sites specified by the plugin. |
| L1 | `loop.train_passes` enables deterministic per-step sampling and sets exported `t_max` to its maximum. The Hy4 pilot samples T=2/3. The named Qwen and Moonlight smoke configs retain fixed depths. |
| L2 | Checkpoint both entry and mixer-plus-layer computation. |
| L3 | Deferred teacher-head recompute removal and larger chunks. Keeping the full teacher distribution across chunks would retain vocabulary-sized tensors throughout backward. A measured GPU head profile should guide upstream-style custom backward and chunk sizing. |
| L4 | Independent merged-weight reference for random adapters at T=1, 2, 3, and 5, including learned-horizon clamping. Tests check nonzero gradients and compare checkpointed and direct backward. |
| L5 | Tiny eager and SDPA forward/backward in FP32 and BF16. Real weights remain outside the CPU lane. |
| L6 | The Qwen configs now use both EOS IDs from the local generation config. |
| I1 | Deferred training/serving precision alignment. Keep FP32 training math and test plugin BF16 tolerances separately. |
| I2 | Prelude documents the once-only entry hook. Stage 2 already tests cached Hy4 parity and skips the folded Engram on repeat passes. |
| I3 | Stage 2 supplies token-budget gradient accumulation. Packing distinct documents stays deferred because it changes mask, Engram and cache boundaries. |
| I4 | Publish the safetensors before the sidecar. Each file is replaced atomically. The pair still needs a shared generation or directory protocol for transactional publication, which would affect the serving contract. |

Periodic checkpoints are kept for pilot comparisons and off-host copies.
Saving on exceptions or SIGTERM was deferred because an interruption can
arrive inside AdamW or a GPU kernel. Resume from the most recent completed
atomic checkpoint.

## Data review additions

KL now defaults to the shifted teacher answer span for supervised and
retention rows. `loss.kl_positions: all` restores prompt KL. The train and
cache commands accept a shard directory or its manifest file. They check
the data producer's per-file tokenizer hashes against local files and
recompute the aggregate fingerprint before loading any base weights.
Training shards are read in manifest order, with held-out splits excluded.
Declared widths, counts, answer spans, stop IDs and pad values are checked.

## Stage 2 review fix pass

- H1. Qwen2.5, Moonlight, and Hy4 use the same cache workflow. Qwen and
  Moonlight construct the base on meta and load only the components used
  in each phase. Moonlight caches layers 0–8 and trains with layers 9–26,
  final norm and head resident on one card. The published configuration
  implies 10,862,809,216 resident BF16 elements, or 20.23 GiB, and
  roughly 0.21 GiB for the 14.11M adapter plus gradients and AdamW states.
  The estimated 2k training peak is 24–28 GiB on one R9700, allowing
  for eager MLA/MoE temporaries, checkpointed activations and runtime slack.
  This is a metadata-based estimate. Hardware fit remains to be measured.
- M1 and L6. The Hy4 config samples T=2/3 deterministically per optimizer
  step, runs a T=3 init check and logs both gradient norms. The two allocated
  horizon slots are both used. The contract allows S≥2, and the 716
  keys and sidecar schema are conserved. The two-slot payload is 62,227,328
  parameters.
- M2. Engram weights are read-only memory maps over verified safetensors
  offsets. Only indexed rows are copied. The runbook provisions at least
  32 GiB host RAM and prefers 64 GiB for filesystem cache.
- M3 and L4. Vendored the pinned PR's dense, text-only forward orchestration
  and exposed a one-row T=1 comparison. The reference shares loaded
  decoder modules with the runner. The CPU comparison crosses several
  sliding-window boundaries and tests Engram at the core entry.
  The upstream vision, KV cache and long-context paths remain out of scope.
- L1 through L3 and L5. Apply the throughput floor to the first steps of a
  resumed process, report BF16 fallback parity as hidden delta and logit KL,
  bound the pilot dataset at 5.2M active tokens in the runbook, and use a
  host tmux session so SSH disconnects preserve training.
- I3. The runbook now checks implicit BF16 Engram RMSNorm epsilon on the
  pinned ROCm stack.
