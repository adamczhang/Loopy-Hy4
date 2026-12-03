# libr4d_hy4flash

Minimal RDNA4 (`gfx12`) out-of-tree kernel plugin for Tencent Hy4-flash on stock Radiance `v2.4.1` (plugin ABI 46).

## Role

Stock Radiance `v2.4.1` does not ship the Hy4-flash MLA sink, sparse QSA/DSA indexer, Engram, iHC, DFly2, or chained quantisation kernels.
`libr4d_hy4flash.so` packages those kernels cleanly as an out-of-tree plugin built against the stock Radiance `v2.4.1` SDK so it coexists with `exl3i.so` and stock `libavx.so` with zero schema disagreements (`rad-schemas`: 0 disagree).

## Usage

Load `libr4d_hy4flash` ahead of `libavx` and `exl3i` when serving Hy4-flash EXL3 models:

```yaml
server:
  kernels: "libr4d_hy4flash,libavx,exl3i"
```

## Provenance

Derived from Code000's [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash) kernel set and upstream Radiance `libr4d`, pruned to Hy4-flash units and schema-aligned to stock Radiance `v2.4.1` ABI 46 by keptn42.
