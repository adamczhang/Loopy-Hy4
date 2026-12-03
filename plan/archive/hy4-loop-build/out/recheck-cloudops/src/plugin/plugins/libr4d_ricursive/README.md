# libr4d_ricursive

Minimal RDNA4 (`gfx12`) out-of-tree kernel plugin for Ricursive models on stock Radiance `v2.4.1` (plugin ABI 46).

## Role

Stock Radiance `v2.4.1` does not ship `head_dim = 128`, `gqa = 10` paged and windowed attention kernels, 4-tap `dflash_conv`, or `valres_lerp`.
`libr4d_ricursive.so` packages these kernels as an out-of-tree plugin built against the stock Radiance `v2.4.1` SDK so it coexists with `exl3i.so` and stock `libref.so` / `libavx.so` with zero schema disagreements (`rad-schemas`: 0 disagree).

## Implemented Ops

- `attn_paged` and `attn_paged_qrow`: `head_dim = 128`, `gqa = 10`, `block_size = 16`, `bf16` query, `bf16` and `i8` KV caches, `causal` in `{0, 1}`, `window >= 0` (`0`, `1024`, `4096`), ragged `cu_seqlens`, and split-KV decode.
- `dflash_conv`: `taps = 4`, `group_size = 16`, `bf16`, block-reset dynamic depthwise convolution.
- `valres_lerp`: `bf16` value-residual blend `lerp(valres, normed, sigmoid(lambda[0]))` accumulated in FP32 with round-to-nearest-even output.

## Usage

Load `libr4d_ricursive` ahead of `libavx` and `exl3i`:

```yaml
server:
  kernels: "libr4d_ricursive,libavx,exl3i"
```
