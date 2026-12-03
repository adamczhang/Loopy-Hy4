# Data review fixes · 2026-12-02

| Review | Change |
| --- | --- |
| H1 | Hy4 uses Tencent's 0.9 temperature and 1.0 top-p for both modes. The deterministic mix targets 50% direct. Documents stay at 2,048 tokens. Verification reports per-source, difficulty and bucket drop rates, length-stop rates and trace percentiles by mode. Added a sample skew stop rule and targeted top-up selectors. |
| M1 | Renamed the package to `loop_data` and its modules to `jsonl.py` and `shards.py`. Tested importing stdlib `inspect` and `tokenize` from the package directory. |
| M2 | Terminal HTTP or response failures are journaled and skipped on resume. Eight consecutive request failures pause scheduling while the in-flight batch drains. |
| M3 | CLI overrides include temperature, top-p, top-k, repetition penalty and seed. Persisted the effective request template in the journal, raw rows and shard manifest and fingerprinted the request. Moonlight's published config has no sampling settings, so the documented project default is 0.7 temperature and 0.9 top-p. |
| M4 | Request Radiance's completion-ID extension for Hy4. Shards preserve the emitted IDs, flag an appended canonical stop when needed, and identify re-tokenized fallbacks. Fallback deltas over two tokens are dropped when completion usage is available. Live response shape remains a GPU-phase check. |
| M5 | The data manifest includes ordered shard entries with relative paths, split, row count and active tokens, tokenizer file hashes and their fingerprint, sequence length, pad and stop IDs, and teacher request identity. The existing single-file handoff remains in the runbook. |
| M6 | Applied short-stem normalization, 8-word overlap and single-word edit signatures to eval and cross-split filtering. Pool manifest reports requested quotas, emitted counts, overlap drops and short-prompt counts. |
| L1–L3 | Retry incomplete HTTP and JSON bodies, use jitter and a 600-second timeout, and publish quota versus emitted counts. |
| L4–L6 | Ask Python submissions to avoid threads, remount the sandbox root and device mounts read-only, tie CPU time to the wall timeout, and require two distinct stdin cases. The read-only source scan counted 1,025 unique eligible TACO/APPS problems under the stronger test rule. |
| L7–L8 | Preserve percent notation, handle common LaTeX delimiters and terminal boxed expressions, and report thinking-mode answers with empty traces separately. Verified answers with empty traces remain eligible. |

## Deferred items

- Automatic trainer manifest validation and the KL/stop-loss scope are trainer-side changes. This pass supplies the schema and retains the verified JSONL handoff.
- The sandbox keeps its process/thread restriction. The prompt states that restriction so solutions can run synchronously.
- The math verifier keeps variable assignments unless they match the reference. Stripping arbitrary variables can accept an answer for the wrong unknown. It accepts terminal boxed answers instead of picking an earlier box that may belong to an intermediate calculation.
- Live u3 request/response parity, measured retained-token yields, and any release review of upstream provenance and licence terms belong to the later GPU or release phase.
