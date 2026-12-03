# Stage 1 trainer design

`trainer/` is a PyTorch package and the `loop-trainer train` / `loop-trainer export` CLI. The stage 1 base is Qwen2.5. The 0.5B smoke configuration uses core layers 8–15 and coda LoRA on 16–19, with stock readout on 20–23.

## Model interface

A backend exposes its layer list, hidden width `H`, and stream count `hc`. `embed(input_ids, attention_mask)` returns the flat residual stream `[B, L, H*hc]` and per-batch context. `prelude` runs the layers before the core and returns the boundary anchor. `run_layer(index, hidden, context, pass_index)` runs one decoder layer. `head(hidden)` handles the final stream merge, norm, and vocabulary projection. `lora_targets(index)` provides projection paths and dimensions through linear modules, with paths matching the export names.

Qwen2 handles rotary embeddings and causal masks in its context. Future adapters can own MLA and MoE dispatch inside `run_layer` and carry token-derived Engram lookups in context. The pass index and model-owned prelude allow Engram work at the anchor or on selected passes. Repeated calls must leave the batch context reusable, including during activation checkpoint recomputation.

## Schedule and files

- `runner.py` runs the frozen prelude, stock pass 0, and stock coda for the free T=1 teacher. Extra passes restart from the gated anchor and use the previous pass's **final** core state in each mixer, matching the export contract. The final pass takes the coda LoRAs. T=1 uses the same stock path throughout.
- `adapters.py` ports the entry, mixer, and horizon-conditioned A/B LoRA from upstream `loop_math.py`. It uses flat F32 gains with initial value 1, per-stream RMS, and the contract's `s_hat = norm_s(previous) * rms(anchor)`. Zero gates and LoRA B matrices make all passes agree at initialization.
- `objective.py` and `cli.py` port the SFT flow from `train_fp8_sft.py`. The stage 1 objective uses next-token CE, full-vocabulary teacher-to-student KL, and Bernoulli KL over the summed stop-token probability. JSONL uses the data team's `ids`, `length`, `prompt_len`, `teacher_span` and `loss_mask` contract. The CLI slices each row to its active length and shifts the CE mask by one. A zero CE mask gives retention with distillation on all active next-token positions. Head projection and loss run in token chunks.
- `model.py` implements the Qwen2 backend and the offline loader. `artifacts.py` saves adapter and optimizer checkpoints, and reads/writes the plugin's paired F32 safetensors and JSON. Export runs from a checkpoint without the base. `tests/` uses random tiny Qwen2 weights.

## Configuration

| Keys | Meaning |
| --- | --- |
| `core_start`, `core_end`, `coda_lora_layers` | Zero-based half-open core interval and contiguous coda LoRA count |
| `T`, `slots` | Training pass count and slot rows. Export uses `t_max = T` and the contract clamps to the trained horizon |
| `entry_rank`, `mixer_rank`, `lora_rank`, `lora_alpha`, `per_pass_conditioning` | Projection sizes, LoRA scale, and pass/remaining offsets |
| `ce_weight`, `kl_weight`, `stop_weight`, `stop_ids`, `seq_len` | Objective weights, stop-token set, and maximum row length |
| `model_path`, `base`, `dtype`, `device`, `seed`, `learning_rate`, `activation_checkpointing` | Local base path and provenance, precision, runtime, and optimizer settings |

The smoke path uses row-wise batches and online anchors. The FP8 kernels, packed anchor store, and ROCm tuning belong to later stages.
