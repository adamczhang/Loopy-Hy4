# drop-l3: held-out set v3 without math Level 3 (2026-12-03)

Owner decision 2026-12-03 11:50 AM: drop math Level 3 from every evaluation set. No GPU, no server, no commit,
no tool change (worktree `t3-24e957fd…` is clean).

## What was built

`out/m4-prep-v3/` from `out/m4-prep-v2/` (v2 untouched; its `SHA256SUMS` still passes) by
`drop-l3/build_v3.py`, which filters `math/Level 3` out of v2 `heldout` and `probe` and writes them through
`loop_data.evaluation.freeze_sets` (the same writer `refreeze.py` uses). That regenerates `m8-half-a` as
`staging_half(heldout)`, the manifest counts and hashes, and the drop log (907 new rows, reason
`v3_drop_math_level3`). Pool, pool manifest, yaml, tokenizer hash and exclusions are copied byte-identical;
`SHA256SUMS` is rebuilt as `refreeze.py` does. Manifest adds `dropped_strata: ["math/Level 3"]` and
`input_sha256.v2_manifest`.

| set | v2 | v3 | math L3 removed |
|---|---|---|---|
| probe | 158 | 142 | 16 |
| m8-half-a | 2,799 | 2,354 | 445 |
| heldout | 5,599 | 4,708 | 891 |

All other strata unchanged (math L4 925/16/462, L5 989/16/495 heldout/probe/half; code and reasoning as v2).

## Verification (`drop-l3/verify.json`, `drop-l3/loader-check/`)

- `sha256sum -c SHA256SUMS`: v3 OK, v2 OK.
- Each v3 set equals the v2 file with the L3 lines removed, byte for byte; half A is both the filtered v2 half
  and `staging_half(v3 heldout)` (the odd-remainder pick did not move).
- Manifest split and drop-log hashes match; held-out/probe disjoint; pool has 0 ID and 0 exact-text overlap
  with v3 held-out+probe; none of the 907 dropped IDs is in the pool. The pool manifest's `exclude_sha256`
  names the v2 files, which are unchanged, so it stays valid. No check needs the dropped rows anywhere.
- Loaders: `collect.jobs` (the `--eval` loader, hy4 codec, 6,144 sequence, 3,072 cap) accepts all three v3
  sets (0 control-token rows); `evaluation score` and `stability` run on v3 probe. `collect --eval --dry-run`
  refuses by design (needs a real endpoint), so the loader was exercised directly.

## Calibration v3 (offline, `out/m4-run/v3/calibration.json`)

The v2 c1 and c8 raw completions, filtered to the 142 v3 probe IDs, were re-scored against v3 `probe.jsonl`;
the graded rows equal the v2 graded rows exactly (same scorer hash), then `loop_data.calibrate` against v3 held-out.

- c1: raw 68.3%, **reweighted 74.12%** (projection 74.1%), decision `keep_v1` (= at or under the 75% ceiling,
  keep the current sets; the label predates v2). 9 cap hits, 1 unparsed.
- c8 cross-check: reweighted 72.0%. v2 graded against v3 held-out also gives 74.12%.
- Margin is thin: 0.9 points under the ceiling.

## For the PM

- Use `SETS=$PLAN/m4-prep-v3` for `m4-gpu-tp.sh`. Its `calibrate` step still names `--output m4-prep-v2`; that
  is only used to print a refreeze command when a swap is chosen, so it is harmless now, but re-running
  calibrate on v3 would write `m4-run/calibration.json` unless `RUN` is set.
- c1-vs-c8 stability is non-identical on v3 (122/142 changed), as on v2 (135/158): pre-existing, not from this change.
