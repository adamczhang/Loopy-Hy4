# radiance-exl3-oot

Out-of-tree EXL3-V3 (`mad` codebook) plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) `v2.4.1` (**Plugin ABI 46**).
Load prebuilt `.so` plugins directly on top of stock `stilldeadcode/radiance:2.4.1`, or build from source against an installed Radiance SDK prefix with zero core patches.

## Why EXL3 (`mad`) First?

This repository focuses on EXL3-V3 (`mad` codebook, 1/8-step fractional bitrates) first for RDNA 4 (`gfx12`) GPUs:

- **Quality per byte:** EXL3-V3 (`mad`) preserves significantly more BF16 logit accuracy per bit than conventional uniform 4-bit formats, verified with KL divergence and top-1 agreement against BF16.
- **Fits real consumer VRAM:** Large dense and MoE models with long context windows fit comfortably on 1x to 4x RDNA 4 cards (R9700 / RX 9070).
- **Complete models:** Every published model keeps all available multimodal towers (vision, video, audio) in BF16 and keeps the best available speculation (native MTP/NextN, DFlash/DFlash2, Dragonfly-2, or N-gram).
- **Stock Radiance compatibility:** All plugins run on unmodified stock Radiance `v2.4.1` with fused RDNA 4 kernels and ABI 46 GPU kernel chaining.

Fresh EXL3-V3 quantizations and plugin updates across the full model set are rolling out over about 1 week.

## Model Support and Roadmap

### Stable

| Model Line | Models and Hugging Face | Status | Plugins Used |
|---|---|---|---|
| **Qwen line** | [Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad) (dense), Qwen 3.5 MoE / Ornith 35B-A3B, Ornith 1.5 9B | Stable | `qwen35_exl3.so`, `qwen35moe_exl3.so`, `exl3i.so` |
| **Gemma 4 dense / edge** | [keptn/gemma4-31b-exl3](https://huggingface.co/keptn/gemma4-31b-exl3), [keptn/gemma4-12b-exl3](https://huggingface.co/keptn/gemma4-12b-exl3), [keptn/nemotron-3.5-bolt-e4b-exl3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) (Gemma 4 arch; excludes 26B-A4B) | Stable | `gemma4_exl3.so`, `exl3i.so` |

### Work in Progress / Beta / Early Preview

| Model Line | Models and Hugging Face | Status | Plugins Used |
|---|---|---|---|
| **Gemma 4 26B-A4B MoE (+ DFlash)** | Gemma 4 26B-A4B MoE with BF16 Vision/Video and DFlash (soon) | WIP | `gemma4_exl3.so`, `exl3i.so` |
| **Tencent Hy4-flash (+ Dragonfly-2)** | [keptn/hy4-flash-exl3](https://huggingface.co/keptn/hy4-flash-exl3) with BF16 Vision/Video and Dragonfly-2 | WIP | `hyv4flash.so`, `libr4d_hy4flash.so`, `exl3i.so` |
| **Ling / Bailing MoE** | [keptn/ling-3.0-flash-sante-exl3](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3) (live), LingSante 3.1 Air VL (next) | WIP | `bailing_exl3.so`, `exl3i.so` |
| **Nemotron (Bolt 74B-A9B)** | Nemotron 3.5 Bolt 74B-A9B (soon; note: Bolt E4B is Gemma 4 arch under Stable above) | WIP | `nemotronh_exl3.so`, `exl3i.so` |
| **Ripple / Ricursive 65B** | Ripple 65B Preview (model in work) | Early Preview / WIP | `ricursive_exl3.so`, `libr4d_ricursive.so`, `exl3i.so` |

## Quick Start

### Option A: Prebuilt release tarball (`gfx1201`) with stock Docker or local Radiance

Download `radiance-exl3-oot-exl3-2.4.1-r3.1-linux-x86_64-gfx1201.tar.gz` from the Codeberg Release page and unpack it:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-exl3-oot-exl3-2.4.1-r3.1-linux-x86_64-gfx1201.tar.gz \
  --strip-components=1 -C ./oot-plugins
```

Mount `./oot-plugins` directly into unmodified `stilldeadcode/radiance:2.4.1` and prepend `/plugins` to `RADIANCE_HOME`:

```bash
# Verify all OOT + stock plugins load cleanly
docker run --rm --entrypoint rad-info \
  -v "$(pwd)/oot-plugins:/plugins:ro" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  stilldeadcode/radiance:2.4.1 --plugins
```

For a local Radiance `v2.4.1` installation, prepend `./oot-plugins` to your stock `RADIANCE_HOME`:

```bash
RADIANCE_HOME="$(pwd)/oot-plugins:/opt/radiance/share/radiance" \
  radiance --config examples/gemma4-tp2.yaml
```

### Option B: Docker overlay image on `stilldeadcode/radiance:2.4.1`

`stilldeadcode/radiance:2.4.1` is a minimal runtime-only container (no CMake, bash, or ROCm/HIP SDK).
`Dockerfile.overlay` layers the prebuilt release tarball (or an unpacked plugin directory) onto `stilldeadcode/radiance:2.4.1` and sets `RADIANCE_HOME=/opt/radiance-exl3-home:/opt/radiance/share/radiance`:

```bash
# Build directly from the downloaded release tarball
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=radiance-exl3-oot-exl3-2.4.1-r3.1-linux-x86_64-gfx1201.tar.gz \
  -t radiance-exl3:2.4.1 .

# Or build from an unpacked ./oot-plugins directory
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=oot-plugins \
  -t radiance-exl3:2.4.1 .

# Verify all plugins in the overlay image
docker run --rm --entrypoint rad-info radiance-exl3:2.4.1 --plugins
```

To compile from source inside a Radiance `v2.4.1` SDK builder image instead, use [`Dockerfile.build`](Dockerfile.build) (see [`docs/BUILD.md`](docs/BUILD.md)).

### Option C: One-command build from source (local Radiance SDK)

```bash
./install.sh --prefix <radiance-sdk-prefix> --home ~/.local/share/radiance
```

`install.sh` checks ABI 46, detects ROCm `gfx12` targets, builds and tests all plugins, installs them into `RADIANCE_HOME`, links missing stock plugins, and runs `rad-info --plugins`.

Copy a serving config from [`examples/`](examples/README.md) and launch stock `radiance`:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-tp2.yaml
```

## Plugins

| Plugin | Role | Models |
|---|---|---|
| `kernels/exl3i.so` | RDNA 4 (`gfx12`) EXL3-V3 dense, MoE (`moe_exl3_gate_up` / `up` / `down`), ABI 46 kernel chaining, AQ v6, rerank, and embeddings | All EXL3 models |
| `kernels/libr4d_hy4flash.so` | RDNA 4 (`gfx12`) Hy4-flash kernel plugin (MLA sink, sparse QSA/DSA, Engram, iHC, DFly2, host disk-backed `embed_lookup_q` with per-row scales) | Hy4-flash (WIP) |
| `kernels/libr4d_ricursive.so` | **Experimental / Early Preview (model in work):** minimal RDNA 4 (`gfx12`) Ripple-65B delta kernel plugin (`moe_top2_route`, `srelu_mul`, `qkv_qk_norm`, `add_rmsnorm` `eps_out`, `rope_gptj` `f32`) | Ripple 65B Preview (Early Preview / WIP) |
| `quantizers/exl3quant.so` | `exl3i` importer for `rad-convert`, codebook stamp checks, and model recipes | All EXL3 models |
| `architectures/qwen35_exl3.so` | Dense Qwen3.5 / 3.6 / 3.8 EXL3 with DFlash / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, and control vectors | Qwen3.5 to 3.8 dense (Stable) |
| `architectures/qwen35moe_exl3.so` | Qwen3.5 MoE EXL3 with routed experts, MTP / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, control vectors, and vision tower | Qwen3.5 MoE, Ornith 35B-A3B (Stable) |
| `architectures/gemma4_exl3.so` | Gemma 4 dense, E2B/E4B (Stable), and 26B-A4B MoE (WIP) EXL3 with control vectors, vision, and audio towers | Gemma 4, Bolt E4B |
| `architectures/bailing_exl3.so` | Ling-3.0 / LingSante hybrid KDA + MLA + MoE EXL3 with fused KDA qkv/f/g, EXL3 shared experts, TP2 fusion, MTP, control vectors, and Air VL vision tower | Ling 3.0 Flash Sante, LingSante 3.1 Air VL (WIP) |
| `architectures/nemotronh_exl3.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_exl3_up`) EXL3 with control vectors | Nemotron 3.5 Bolt 74B-A9B (WIP) |
| `architectures/hyv4flash.so` | Tencent Hy4-flash EXL3-V3 MoE (`shared_side` overlap), sparse MLA, Engram (RAM + disk), Dragonfly-2, control vectors, and vision tower | Hy4-flash (WIP) |
| `architectures/ricursive_exl3.so` | **Experimental / Early Preview (model in work):** Ricursive Ripple-65B-Preview EXL3-V3 MoE (72-layer hybrid sliding/full attention, top-2 softmax MoE, TP2/TP4 rerank, control vectors) | Ripple 65B Preview (Early Preview / WIP) |

> **Hy4-flash on stock Radiance `v2.4.1`:** `hyv4flash.so` and `libr4d_hy4flash.so` load and run Hy4-flash EXL3-V3 weights cleanly on stock `v2.4.1`, including both `ngram-placement: ram` and `ngram-placement: disk` (per-row `RowScale` direct I/O). Because stock `v2.4.1` core does not yet include the Hy4 vision processor or Jinja `str.format()`, use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on stock `v2.4.1` (see [`plugins/hyv4flash_exl3/README.md`](plugins/hyv4flash_exl3/README.md)). Full Hy4 image and video serving requires upstream Hy4 processor support in Radiance core (or Code000's `RadianceHy4Flash` binary).

## Documentation

- [Build, CMake Options, Tests, and Packaging (`docs/BUILD.md`)](docs/BUILD.md)
- [Stock Radiance v2.4.1 Feature Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md)
- [Legacy Debt Cleanup and Ownership Plan (`docs/CLEANUP_AND_OWNERSHIP.md`)](docs/CLEANUP_AND_OWNERSHIP.md)
- [Ready-to-Use Serving Examples (`examples/README.md`)](examples/README.md)
- Plugin guides: [`exl3i`](plugins/exl3i/README.md), [`exl3quant`](plugins/exl3quant/README.md), [`hyv4flash`](plugins/hyv4flash_exl3/README.md), [`libr4d_hy4flash`](plugins/libr4d_hy4flash/README.md), [`ricursive_exl3`](plugins/ricursive_exl3/README.md), [`libr4d_ricursive`](plugins/libr4d_ricursive/README.md), [`qwen35_exl3`](plugins/qwen35_exl3/README.md), [`gemma4_exl3`](plugins/gemma4_exl3/README.md), [`bailing_exl3`](plugins/bailing_exl3/README.md), [`nemotronh_exl3`](plugins/nemotronh_exl3/README.md)

## Credits and Acknowledgments

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance core, Plugin ABI 46, out-of-tree SDK, and stock architectures.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Hero422](https://huggingface.co/Hero422) ([rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: Foundational `exl3i` RDNA 4 dense kernels, `exl3quant` base, and `qwen35_exl3` dense plugin.
- **[Dylan Johnston](https://github.com/Dyluhn) ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0) via [Mikael Koskinen](https://github.com/mikoskinen) ([r9700-exact-serving](https://github.com/mikoskinen/r9700-exact-serving), Apache-2.0)**: Foundational EXL3 MoE contract, reference, device kernels, and `MoeQ` wiring.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: Original Hy4-flash architecture and kernel foundation (`hyv4flash`, `libr4d_hy4flash`) and initial `qwen35_exl3` skeleton.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn))**: Out-of-tree ABI 46 monorepo packaging, `exl3i` ABI v6 extensions, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `qwen35moe_exl3` fixes and optimizations, and Hy4-flash EXL3-V3 integration.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
