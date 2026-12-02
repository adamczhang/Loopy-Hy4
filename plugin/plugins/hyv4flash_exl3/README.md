# hyv4flash_exl3 (`hyv4flash.so`)

Out-of-tree architecture plugin for **Tencent Hy4-flash** (EXL3-V3 MoE and dense projections, MLA with sparse QSA/DSA indexer, Engram tables, DFly2 speculation, and vision/video tower) targeting **Radiance `v2.4.1`** (Plugin ABI 46).

## Capabilities and Stock `v2.4.1` Notes

- Builds directly against an installed stock Radiance `v2.4.1` SDK prefix with zero core patches.
- Serves EXL3-V3 (`mad` codebook) routed experts via `rad::exl3::MoeQEXL3` (`exl3i.so`) with whole-expert tier placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`) across TP1, TP2, and TP4.
- **Stock Radiance `v2.4.1` core gaps:**
  1. Stock `v2.4.1` `core/text/minja` does not implement Python `str.format()`. Pass `override-chat-template: examples/hy4-chat-template.jinja` (identical output using Jinja `~` concatenation) to enable `/v1/chat/completions`, thinking, and tool calling.
  2. Stock `v2.4.1` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 46 has no vision-processor plugin hook). Pass `mm-max-patches: 0` on stock `v2.4.1` for text serving. Full Hy4 image and video serving requires upstream Hy4 vision processor support in Radiance core (or Code000's `RadianceHy4Flash` binary).

## Quick Launch (TP2 on Stock Radiance `v2.4.1`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml):

```bash
RADIANCE_HY4_ENGRAM_EPS=f32 \
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)).
EXL3-V3 integration, whole-expert placement, and stock Radiance `v2.4.1` ABI-46 out-of-tree adaptation by **keptn42**.
