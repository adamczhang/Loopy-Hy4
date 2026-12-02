# Building and Verifying `radiance-exl3-oot`

This guide covers manual CMake builds, per-plugin toggles, host and GPU test suites, release packaging, and recipe tools.
For a one-command install, see [`install.sh`](../install.sh) in the [root README](../README.md).

## Prerequisites

Install stock [Radiance](https://codeberg.org/StillDeadcode/radiance) `v2.4.1` (Plugin ABI 46) into `<sdk-prefix>` so CMake finds `radianceConfig.cmake`.
No Radiance core source tree is required at build time.

## Repository Layout

- `cmake/`: Shared ABI 46 guard (`Exl3OotHelpers.cmake`) and host SIMD helper (`RadSimdLevels.cmake`).
- `common/exl3import/`: EXL3-V3 wire format, `mad` codebook headers, bit-exact C99 reference decoder (`-ffp-contract=off`), and `exl3i` ABI (`EXL3I_IFACE_VERSION = 6`, `EXL3I_MOE_IFACE_VERSION = 5`).
- `common/exl3_arch/`: Shared C++20 EXL3 architecture helpers (`exl3_dense_op.h`, `exl3_fuse.h`, `rad_block_mlp_exl3.h`, `rad_block_moe_q_exl3.h`).
- `common/tests/`: Standalone host test harness (`rad_test.h`, `arch_fakes.h`, `oot_claim_stubs.cpp`).
- `plugins/`: One directory per plugin (`exl3i`, `libr4d_hy4flash`, `libr4d_ricursive`, `exl3quant`, `qwen35_exl3`, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `hyv4flash_exl3`, `ricursive_exl3`).
- `examples/`: Copy-paste serving configs and `hy4-chat-template.jinja`.
- `tools/`: Recipe checker (`exl3_recipe_check.py`), level stamp helper (`exl3_level_stamp.py`), release packager (`package_release.sh`), and end-to-end verification (`verify_oot.sh`).

## Manual CMake Builds

### Host-only build and unit tests (no ROCm required)

```bash
cmake -S . -B build-host -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DEXL3_BUILD_HIP=OFF
cmake --build build-host -j
ctest --test-dir build-host -L host --output-on-failure
```

### Full RDNA 4 (`gfx12`) build, install, and plugin check

```bash
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_PLUGIN_INSTALL_HOME=<radiance-home> \
  -DEXL3_BUILD_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j
ctest --test-dir build-hip -L host --output-on-failure
cmake --install build-hip
```

Verify registration against stock Radiance:

```bash
RADIANCE_HOME=<radiance-home> <sdk-prefix>/bin/rad-info --plugins
```

On a machine with a `gfx12` GPU, run the device selftests:

```bash
ctest --test-dir build-hip -L gpu --output-on-failure
```

### Single-plugin iteration

Disable unused plugins to rebuild only the plugin you are editing:

```bash
cmake -S . -B build-gemma4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF \
  -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF \
  -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF \
  -DEXL3_BUILD_GEMMA4=ON
cmake --build build-gemma4 -j
ctest --test-dir build-gemma4 -L host --output-on-failure
```

## CMake Options

| Option | Default | Description |
|---|---|---|
| `EXL3_BUILD_TESTS` | `ON` | Build host unit, `dlopen` claim, and (when HIP is enabled) GPU tests |
| `EXL3_BUILD_HIP` | `ON` | Build `gfx12` HIP kernel plugins (`exl3i.so`, `libr4d_hy4flash.so`, `libr4d_ricursive.so`) when ROCm is available |
| `EXL3_BUILD_KERNELS` | `ON` | Build `plugins/exl3i` (`exl3i.so` and host/GPU kernel tests) |
| `EXL3_BUILD_QUANT` | `ON` | Build `plugins/exl3quant` (`exl3quant.so`) |
| `EXL3_BUILD_QWEN35` | `ON` | Build `plugins/qwen35_exl3` (`qwen35_exl3.so`, `qwen35moe_exl3.so`) |
| `EXL3_BUILD_GEMMA4` | `ON` | Build `plugins/gemma4_exl3` (`gemma4_exl3.so`) |
| `EXL3_BUILD_BAILING` | `ON` | Build `plugins/bailing_exl3` (`bailing_exl3.so`) |
| `EXL3_BUILD_NEMOTRONH` | `ON` | Build `plugins/nemotronh_exl3` (`nemotronh_exl3.so`) |
| `EXL3_BUILD_HY4` | `ON` | Build `plugins/hyv4flash_exl3` (`hyv4flash.so`) and `plugins/libr4d_hy4flash` (`libr4d_hy4flash.so`) |
| `EXL3_BUILD_RICURSIVE` | `ON` | Build `plugins/ricursive_exl3` (`ricursive_exl3.so`) and `plugins/libr4d_ricursive` (`libr4d_ricursive.so`) (Experimental / Early Preview) |
| `EXL3_OOT_GFX12_TARGETS` | auto | Explicit `gfx12` target list (falls back to `RAD_GPU_TARGETS`, then `CMAKE_HIP_ARCHITECTURES`) |
| `EXL3I_ALIGN_PAGE` | `ON` | Align `exl3i` HIP device functions to 4 KiB (`-falign-functions=4096`) |
| `EXL3I_BUILD_ID` | git hash | Override build ID reported by `exl3i.so` in `rad_plugin_info` |
| `RAD_PLUGIN_INSTALL_HOME` | SDK default | Destination `RADIANCE_HOME` directory used by `cmake --install` |

## Docker Builds

- **Runtime overlay (`Dockerfile.overlay`):** Layers a prebuilt release `.tar.gz` or locally built plugin directory onto the minimal `stilldeadcode/radiance:2.4.1` runtime image (`RADIANCE_HOME=/opt/radiance-exl3-home:/opt/radiance/share/radiance`).
- **Source build (`Dockerfile.build`):** Compiles all plugins inside a Radiance `v2.4.1` SDK builder image (`CMake` + `ROCm/HIP` + `radianceConfig.cmake`) using `./install.sh --no-stock-links`, then copies `/opt/radiance-exl3-home` into `stilldeadcode/radiance:2.4.1`:

```bash
docker build -f Dockerfile.build \
  --build-arg BUILDER_IMAGE=<your-radiance-v2.4.1-sdk-image> \
  --build-arg RADIANCE_PREFIX=/usr/local \
  --build-arg RADIANCE_IMAGE=stilldeadcode/radiance:2.4.1 \
  --build-arg GPU_TARGETS=gfx1201 \
  -t radiance-exl3:2.4.1 .
```

## End-to-End Verification and Release Packaging

Run the full out-of-tree gate (full build, host and `dlopen(RTLD_NOW)` claim tests, `cmake --install`, combined `RADIANCE_HOME=<oot>:<stock>` `rad-info --plugins`, `rad-schemas` 0-disagree check against all stock kernel plugins, chained scalar-load ISA audit, and isolated per-plugin builds):

```bash
bash tools/verify_oot.sh <sdk-prefix> <work-dir>
```

Package built `.so` plugins into a drop-in release tarball with `SHA256SUMS`:

```bash
bash tools/package_release.sh <radiance-home-overlay> exl3-2.4.1-r3.1 linux-x86_64-gfx1201 <out-dir>
```

## Recipe and Level Tools

Check a recipe against an EXL3 level directory and checkpoint:

```bash
python3 -B -I tools/exl3_recipe_check.py \
  --recipe plugins/exl3quant/recipes/<model>.recipe <level-dir> <checkpoint-dir>
```

Write a `mad` codebook `stamp.json` to an EXL3 level directory that does not have one:

```bash
python3 -I tools/exl3_level_stamp.py <level-dir>
```
