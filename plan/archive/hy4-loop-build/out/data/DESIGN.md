# Distillation data design · 2026-12-02

Use five permissively licensed training sources. Eligible counts are normalized unique prompts from a read-only scan, before
blocklists, split decontamination and the model's sequence limit.

| Bucket and source | Licence | Upstream train rows | Eligible in pinned files |
| --- | --- | ---: | ---: |
| Math · [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | CC BY 4.0 | 1M in train_1M | 289,207 |
| Code · [TACO](https://huggingface.co/datasets/BAAI/TACO) | Apache-2.0, with upstream MIT/CC BY 4.0 material | ≈25,000 | 696 |
| Code · [APPS](https://huggingface.co/datasets/codeparrot/apps) | MIT | 5,000 | 332 |
| Science MC · [QASC](https://huggingface.co/datasets/allenai/qasc) | CC BY 4.0 | 8,134 | 7,564 |
| Chat · [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | MIT | 207,865 in train_sft | 68,928 |

Order each bucket by a stable normalized prompt hash, excluding exact duplicates
and 13-word overlap with the evaluation and BetterBench blocklists. Short
stems also use punctuation-insensitive matching, 8-word overlap and single-word
edits. Apply the same filters across the hash-based train, held-out and probe
splits. UltraChat contributes only the opening user turn. Carry
source revision, split, file and row attribution through the pool manifest.
For the **5M-token pilot**, offer up to 8,000 math, 1,000 code, 5,000 science
and 2,000 chat prompts. For **15M unique tokens**, offer up to 35,000 math,
1,025 code, 7,500 science and 9,500 chat. Both use these same sources and
reserve 4% of prompts for held-out (~150k active tokens for the pilot) and 1%
for paired probes. Hy4 uses a **50% direct / 50% thinking** target to limit
truncation at the 2,048-token document ceiling. Requiring at least two distinct
stdin cases leaves 1,025 unique eligible code prompts before decontamination,
so the proposed 25% code share is unlikely. Recount after the sample to set
the final mix. OpenMathInstruct's synthetic problems use its released
consensus answers as labels. Use one teacher run per model and settings
fingerprint.

**Trainer contract.** JSONL, one document per row, fixed 2,048-element `ids`
and `loss_mask` arrays. `length` is active length, `prompt_len` is the
assistant-generation prefix length, and `teacher_span: [prompt_len, length]`
is the half-open assistant continuation, including the turn terminator.
`loss_mask` is token-aligned (1 in that span for CE, 0 elsewhere), and is
all zero for chat retention. For predict-next CE use `loss_mask[1:length]`
against logits for `ids[:length-1]`. Slice to `length` for unpadded CE/KL,
cache construction and any doc packing. Each shard contains one split. Other
fields are `id`, `split`, `bucket` and `think`. The frozen T=1 path
computes KL online. `manifest.json` lists each shard path, split, row count
and active token count, along with the tokenizer asset hashes and canonical
fingerprint, padding and stop IDs, and teacher request fingerprint.

**Collection.** Nonstreaming OpenAI-compatible chat completions against one
base model running at T=1. One process with a bounded thread pool (16 clients
for Hy4), capped output length, retry/backoff, and a transactional SQLite
checkpoint keyed by prompt ID. Terminal failures are checkpointed and skipped
on resume. Export by prompt ID. Store reasoning, final text and emitted
completion IDs where available. Shard rows flag re-tokenized IDs and any
appended terminator. For fallback, reject a re-tokenized count more than two
tokens from the server count when reported. `--dry-run` uses an
in-process fake loopback server and is isolated in the checkpoint.

- Hy4 uses temperature 0.9 and top-p 1.0, with Radiance top-k and min-p disabled. [Tencent Hy4-flash quickstart](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/README.md#quickstart)
- Qwen uses temperature 0.7, top-p 0.8, top-k 20, and repetition penalty 1.1. [Qwen generation config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/eaa56b5/generation_config.json)
- Moonlight publishes no sampling recommendation in its generation config. The project fallback uses temperature 0.7 and top-p 0.9. [Moonlight generation config](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/blob/main/generation_config.json)

**Checks.** Math final-answer match (exact normalized text or exact numeric
equivalence), MC choice-label match, Python stdin/stdout tests in an isolated
subprocess with time and resource limits, and structural checks on every
answer. Text-only chat passing structural checks is KL retention. Rejected,
truncated and overlength documents are dropped as whole units. Encode Qwen
with its local tokenizer.json, Moonlight with its local TikToken assets, and
Hy4 with pinned Tencent HF tokenizer files (~9.4 MB). Check 100 rendered Hy4
prompts and exact token IDs against u3 during preflight. Verification reports
drop and truncation rates and trace length percentiles by source, difficulty and
reasoning mode. Tokenization reports any further attrition.
