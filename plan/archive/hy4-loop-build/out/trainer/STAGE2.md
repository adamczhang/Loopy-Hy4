# Trainer Stage 2

Moonlight binds the released Transformers 4.57 DeepSeek-V3 decoder. The model
repository's original routing code was checked against it. The installed
decoder supplies differentiable routed experts, score correction bias,
shared experts, and MLA. LoRA is injected into the FP32 score projection
before sigmoid. The local loader uses the installed model class.

Hy4 vendors the text-layer components from PR 50903 at
`0522432a32b2e89b0020fe28e8ffed350992b561`. The loader selects text tensors
from sharded safetensors, applies PR checkpoint-name conversions, and leaves
vision, drafter and compressed indexer tensors on disk. Indexed layers use
full causal attention through 2,048 tokens. Sliding layers use their local
window. The attention callable receives the sink through the layer instance
for a future sink-aware implementation.

For cache generation the backend loads layers 0–10, the boundary Engram
transform and CPU-mapped Engram lookups. The saved anchor includes the
layer 11 Engram once. Training loads layers 11–41 and consumes cached coda
lookup rows while computing coda Engram gates on the current hidden state.
The active token IDs, base revision, precision and loop boundary bind the
cache to the run. The training model starts on meta and streams the modules
for its phase to their execution devices.

Expert banks remain packed FP8, with 128×128 inverse scales. MI300X FNUZ
conversion adjusts negative zero and NaN codes and doubles the FP32 block
scales. The grouped Triton port dequantizes weight tiles and computes the
frozen expert backward with the clipped SwiGLU derivative. CPU uses the same
routing schedule with eager per-expert matmuls. Non-expert FP8 projections
are dequantized at load to the execution dtype.

The existing adapter file contract is used for both architectures. The
Hy4 production schema has a 12,288-wide workspace and 64,948,288 adapter
parameters. Configuration and checkpoint index were read without loading
the real bases. CPU coverage includes a full-width synthetic export and a
tiny synthetic FP8 checkpoint running the complete cache/train/export flow.
GPU kernel parity, speed and real-checkpoint logits remain for the pilot.
