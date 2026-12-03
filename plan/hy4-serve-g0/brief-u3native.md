# Brief: u3-native research (Opus, desk only)

First read `brief-common.md` in this folder (project, design choices, rules, report format). Your name for outputs:
`u3-native` (write to `plan/hy4-serve-g0/out/u3-native/`). Desk only: **no GPU, no builds, no servers, no spending,
no edits outside your out folder.** Reading files and short CPU scripts on small slices of the u3 file are fine
(read-only; check drive temps before any read over a few GB).

## Decision (owner, 2026-12-03)

Train the adapter **u3-native**: the frozen base in training and the T=1 KL teacher are the IQR-V4 u3 container we
serve (`/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad`, 129 GB), not Tencent's
FP8 weights (287 GB). Reason: the training data is collected from u3, and the adapter is served on u3; training on
FP8 learns corrections for a slightly different model.

## Questions (answer each with evidence: file:line, commands run, numbers)

1. **A PyTorch decoder for u3.** The trainer needs to unpack u3 weights (all formats the container uses: routed
   experts incl. gate_up trellis codes, shared expert, attention, embeddings/head, Engram tables) to BF16 per layer,
   just in time, forward and backward (base frozen; only activation grads flow).
   - Is there a reference decoder anywhere: keptn's quantizer (repo renamed to hy4-flash-exl3, IQR files purged
     upstream; check our vendored copy `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plugin/`, its git
     history, pip/uv caches, SERVE), exllamav3's EXL3 trellis reference (Python/Torch), Code000's engine
     (`/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/engine/.worktrees/c9e9`, read-only: decode kernels,
     `rad-convert`, `tools/`, `data/kernels_hy4.py`)?
   - If none: how big is a port of Radiance's HIP decode to PyTorch/Triton (per format), and how do we verify it
     bit-exact (e.g. Radiance dumping a dequantized tile for chosen layers; is there an existing dump/debug path?).
   - The `.rad` container layout: how the trainer would read tensors (header, offsets, per-tensor format ids).
2. **Fit and speed on one MI300X 192 GB:** packed weights + per-layer unpack scratch + activations (2,048-token rows,
   recompute) + the prelude cache + adapter/optimizer. Unpack cost per step vs the FP8 plan's step time (see
   `plan/archive/hy4-loop-build/out/inputs/REPORT.md` section 5 and `hy4-pytorch.md`). Routed experts: unpack only the
   experts hit in the batch? Effect on the pilot cost projection ($/150 steps).
3. **Local training?** 4x R9700 (32 GB each, HIP 0 is the owner's gaming card, HIP 4 the iGPU — never), 121 GiB host
   RAM (Radiance serving peaks at 107.5 GiB). Layers needed in memory: 11-41 (gradient flows from the loss back
   through 29-41 to the coda and core). Feasible on 3 or 4 cards with layer pipelining, or not? One paragraph.
4. **What changes in the plan and code:** trainer backend (`trainer/` Hy4 backend currently loads FP8 via the
   vendored transformers PR 50903 modules), M3, M6 pre-flight parity (against Radiance's output on u3 instead of
   Tencent's model code), data, budget. Any risk that makes u3-native a bad idea (e.g. gradients through 3-bit
   weights being too noisy is NOT a concern — the base is frozen — but say if you find a real one).

## Deliverables

`out/u3-native/REPORT.md` (plain language first: verdict, effort in agent-days, cost delta; then evidence), and a
short `plan-changes.md` (proposed edits to `plan.md` milestones). Report in the 10-line format.
