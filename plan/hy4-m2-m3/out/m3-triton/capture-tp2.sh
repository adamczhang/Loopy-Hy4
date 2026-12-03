#!/usr/bin/env bash
# m350 layer-tap capture on the current engine: unmodified stock Radiance v2.4.1 + keptn's plugin r3.2
# with our loop (keptn branch hy4-loop/port-r3.2, commit 8452620, plugin home keptn/.home), loop OFF.
# Run inside the PM's heavy/GPU lock. The KLD-record workload prefills one prompt and exits.
#
# Taps: keptn's hyv4flash declares dbg.<key>.<layer> PERSIST buffers under RADIANCE_HY4_TAPS=1
# (hyv4flash_common.h "debug taps"); stock's buffer probe (core/engine_probe.cpp) writes each named
# one to RADIANCE_DUMP_DIR/<step>-<phase>-<name>.bin at log level trace. KLD mode turns off stock's
# step issued ahead (engine.cpp step_loop), so the read is the prefill's own values. No engine edit.
#
# Optional env:
#   CAPTURE_MOE_MODE=f16  force keptn exl3i's routed experts to f16 activations (EXL3I_MOE_MODE;
#                         default auto, which picks int8 for long routed runs). The f16 capture is
#                         the engine's own int8-activation floor and the parity calibration.
#   PIN_TOP=<f>           override expert-pin-top (placement only: host-tier experts are copied to
#                         VRAM and run on the GPU, so numerics do not change). For a VRAM shortfall.
#   CONFIG_CHECK_ONLY=1   write engine.yaml, run `radiance --check`, stop (no GPU).
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: bash capture-tp2.sh PREPARED_CAPTURE_DIRECTORY" >&2; exit 2; }
capture=$(realpath "$1")
project=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
bin=/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance      # stock v2.4.1, read-only
keptn="$project/keptn"
home="$keptn/.home"                                                     # r3.2 + hy4-loop (8452620)
source_yaml="$project/plan/hy4-m2-m3/out/keptn-port/scripts/tp2-m350-nospec.yaml"   # Gate 1 recipe
rocm=/opt/rocm/core-10.2                                                 # the stock build's ROCm
findmnt /run/media/adam-zhang/LAB
findmnt /run/media/adam-zhang/SERVE
[[ -x "$bin" && -e "$home/architectures/hyv4flash.so" && -e "$home/kernels/exl3i.so" ]] \
    || { echo "Missing stock binary or keptn plugin home" >&2; exit 2; }
[[ "$(git -C "$keptn" rev-parse --short=7 HEAD)" == 8452620 ]] \
    || { echo "keptn is not at 8452620; ask the PM which plugin build to capture" >&2; exit 2; }
[[ -s "$capture/corpus.jsonl" && -s "$capture/tap-list.txt" ]]
[[ ! -e "$capture/kld/kld.json" ]] || { echo "Choose a fresh capture directory." >&2; exit 2; }
mkdir -p "$capture/taps"
rows=$(cat "$capture/max-rows.txt")
[[ "$rows" == 256 || "$rows" == 1024 ]]
moe_mode=${CAPTURE_MOE_MODE:-auto}
[[ "$moe_mode" == auto || "$moe_mode" == f16 ]] || { echo "CAPTURE_MOE_MODE is auto or f16" >&2; exit 2; }
grep -qE '^    kv-cache-dtype: bf16$' "$source_yaml" || { echo "Source YAML must keep bf16 KV" >&2; exit 2; }
grep -qE '^  kernels: ".*exl3i.*"$' "$source_yaml" || { echo "Source YAML lost exl3i" >&2; exit 2; }
# Keep Gate 1's placement, host pool, bf16 KV and kernels line. A one-row workload needs smaller tap
# buffers and no cross-request prefix cache; KLD mode serves nothing, so the port is unused.
pin_rule='s/^    expert-pin-top: .*/&/'
[[ -n ${PIN_TOP:-} ]] && pin_rule="s/^    expert-pin-top: .*/    expert-pin-top: $PIN_TOP/"
sed -E \
    -e '/^server:$/a\  log: trace' \
    -e "s/^    max-num-batched-tokens: .*/    max-num-batched-tokens: $rows/" \
    -e 's/^    max-num-seqs: .*/    max-num-seqs: 1/' \
    -e '/^    prefix-(cache-mib|resume): /d' \
    -e "$pin_rule" \
    "$source_yaml" > "$capture/engine.yaml"
printf '    no-prefix-cache: true\n    kld-record: "%s/kld"\n    kld-corpus: "%s/corpus.jsonl"\n' \
    "$capture" "$capture" >> "$capture/engine.yaml"
printf '%s\n' "$moe_mode" > "$capture/moe-mode.txt"

unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES RADIANCE_LOOP_ADAPTER RADIANCE_LOOP_GRAPH \
    RADIANCE_LOOP_PASSES RADIANCE_LOOP_DAMP RADIANCE_LOOP_CORE RADIANCE_LOOP_MODE RADIANCE_LOOP_ROUTE \
    RADIANCE_LOOP_ENGRAM RADIANCE_HY4_PIPE RADIANCE_HY4_PREFILL RADIANCE_HY4_INDEXER \
    RADIANCE_HY4_CVEC_TAPS EXL3I_MOE_MODE EXL3I_MOE_FORM
export RADIANCE_HOME="$home" ROCM_PATH="$rocm" PATH="$rocm/bin:$PATH" LD_LIBRARY_PATH="$rocm/lib"
"$bin" --config "$capture/engine.yaml" --check > "$capture/engine-check.txt" 2>&1
if [[ ${CONFIG_CHECK_ONLY:-0} = 1 ]]; then exit 0; fi

if pgrep -fa '[/]bin/radiance'; then
    echo "A Radiance process is already running. Ask the PM to check the lane." >&2
    exit 1
fi
for h in /sys/class/hwmon/hwmon*; do
    if [[ "$(cat "$h/name")" = nvme ]]; then
        temp=$(cat "$h/temp1_input")
        printf '%s %s°C\n' "$(xargs < "$h/device/model")" "$((temp / 1000))"
        (( temp < 81000 )) || exit 1
    fi
done
# HIP 0,2 must be PCI buses 03 and 09 (the x8 cards); never HIP 4 (the iGPU).
[[ ${HIP_VISIBLE_DEVICES:-} == 0,2 ]] || { echo "Expected HIP_VISIBLE_DEVICES=0,2." >&2; exit 2; }
buses=$("$project/trainer/.venv/bin/python" -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))')
echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES -> buses $buses" | tee "$capture/card-map.txt"
[[ "$buses" == "03 09" ]] || { echo "Card mapping is not 03 09; stopping." >&2; exit 2; }

export OMP_NUM_THREADS=4 RADIANCE_HY4_ENGRAM_EPS=f32 RADIANCE_HY4_TAPS=1 RADIANCE_LOG_STEPS=1
[[ "$moe_mode" == f16 ]] && export EXL3I_MOE_MODE=f16
export RADIANCE_DUMP_BUF="$(cat "$capture/tap-list.txt")" RADIANCE_DUMP_DIR="$capture/taps"
export RADIANCE_DUMP_BYTES=$((rows * 12288 * 2))
exec timeout --signal=TERM 1800 "$bin" --config "$capture/engine.yaml" > "$capture/engine.log" 2>&1
