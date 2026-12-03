# M3 local verification (engine: stock Radiance v2.4.1 + keptn r3.2, commit 8452620)

Updated 2026-12-03 for the engine move. Everything here uses unmodified stock Radiance v2.4.1
(`/run/media/adam-zhang/LAB/Projects/Radiance`, binary `build/bin/radiance`, read-only) and keptn's plugin r3.2 with
our loop (`keptn/`, branch `hy4-loop/port-r3.2`, commit `8452620`, plugin home `keptn/.home`), ROCm core-10.2, bf16 KV.
The loop is off for every capture. Nothing is built inside either tree.

Run from the trainer worktree (`/home/adam-zhang/.t3/worktrees/hy4-loop-adapter/t3-b4da79af-18c611660bdfa03e`). The
PM grants each lane in order; every step below runs alone under the heavy lock. Check drive temperatures before each
m350 load (pause new disk-heavy work at 81 °C). HIP 0 must be PCI 03 and HIP 2 PCI 09; never HIP 4.

```bash
set -euo pipefail
findmnt /run/media/adam-zhang/LAB
findmnt /run/media/adam-zhang/SERVE
PROJECT=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
OUT="$PROJECT/plan/hy4-m2-m3/out/m3-triton"
LOCK=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
PY="$PROJECT/trainer/.venv/bin/python"
CFG="$PWD/trainer/configs/hy4-flash-m350-mi300x.json"
RAD=/run/media/adam-zhang/SERVE/models/hf/keptn/hy4-flash-exl3/hy4-flash-exl3-v3-m350.rad
STAMP=$(date +%Y%m%d-%H%M%S)
SHORT="$OUT/capture-short-$STAMP"   SHORT_F16="$OUT/capture-short-f16-$STAMP"
SWA="$OUT/capture-swa-$STAMP"       SWA_F16="$OUT/capture-swa-f16-$STAMP"
DUMP_BUILD="$PWD/.cache/rad-decode-build"
export HY4_M350_RAD="$RAD" PYTHONPATH="$PWD/trainer/src"
export TRITON_CACHE_DIR="$PWD/.cache/triton-m350" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES

temps() {
    for h in /sys/class/hwmon/hwmon*; do
        if [[ "$(cat "$h/name")" == nvme ]]; then
            local temp
            temp=$(cat "$h/temp1_input")
            printf '%s %s°C\n' "$(xargs < "$h/device/model")" "$((temp / 1000))"
            (( temp < 81000 )) || return 1
        fi
    done
}
cards() {  # cards "0,2" "03 09"
    local buses
    buses=$(HIP_VISIBLE_DEVICES=$1 "$PY" -I -c 'import torch; print(" ".join("%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(torch.cuda.device_count())))')
    echo "HIP_VISIBLE_DEVICES=$1 -> buses $buses"
    [[ "$buses" == "$2" ]]
}
temps
```

## (a) Heavy CPU lane: engine decode dump and the 46 real-tensor cases, 1 min (DONE 2026-12-03 09:58–09:59 CT)

```bash
cmake -G Ninja -S trainer/tools/rad-decode-dump -B "$DUMP_BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-14
flock -x "$LOCK" ninja -C "$DUMP_BUILD" -j32
flock -x "$LOCK" env HY4_RAD_DECODE_DUMP="$DUMP_BUILD/rad-decode-dump" OMP_NUM_THREADS=16 \
    "$PY" -m pytest -q -rs trainer/tests/test_rad.py trainer/tests/test_rad_device.py \
    -k 'm350_trunk_bitwise or m350_experts_bitwise or engine_decode_dump'
```

Result on the desk: 46/46 `test_rad.py` real-tensor cases pass with their oracles now compiled from stock v2.4.1
(`libquant/lq_grid.cpp`, `core/format/encoding.cpp`) and keptn `8452620` (`common/exl3import/common/exl3i_decode.c`,
`exl3_decode.c`; these differ from the fork's copies), and `rad-decode-dump` equals the trainer's CPU decoders bit for
bit on 47 slices (the same 46 plus one). `HY4_RADIANCE_SRC` / `HY4_KEPTN_SRC` override the oracle source paths.

The tool links stock v2.4.1's build archives (`Radiance/build/core/librad_core.a` and the vendor archives, as stock's
`rad-convert` does: C++20, `RAD_HAVE_HIP=1`, OpenMP, core-10.2 HIP) and registers two decoder plugins: stock's
`libquant.so` (trunk formats) and keptn's `build-hy4loop/radiance_home/quantizers/exl3quant.so` (the EXL3-V3 decoder,
`keptn/common/exl3import/common/exl3i_decode.c` at `8452620`; same file as `keptn/.home`). The configure step is light;
CMake cache variables `RAD_SOURCE`, `RAD_BUILD`, `KEPTN_BUILD`, `ROCM_ROOT` override the defaults. The test compares
every real-tensor slice (trunk formats and the six expert (kind, rate) pairs) with the trainer's CPU decoders, as FP32 bits.

## (b) GPU lane: Triton bit parity and the engine decode dump on HIP 0, 5–10 min

```bash
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 HY4_REQUIRE_GPU=1 HY4_RAD_DECODE_DUMP="$DUMP_BUILD/rad-decode-dump" \
    "$PY" -m pytest -q -rs trainer/tests/test_rad_device.py -k 'inventory or matches_reference'
```

`HY4_RAD_DECODE_DUMP` points at the tool built in (a), so `test_engine_decode_dump_matches_reference` runs here
instead of skipping (8 tests, none skipped). If (a)'s build directory is gone, re-run (a) first.

Unchanged by the engine move (the Triton decoder is compared with the trainer's CPU decoders, which (a) ties to
keptn's decoder). Six kind/rate pairs on two layers each; whole banks staged; experts 0, 15, 16, 511; first, middle
and last slices and full matrices in FP32 and BF16; batched pair outputs; grouped GEMM gradients.

## (c) GPU lane: TP2 tap captures on HIP 0+2, four loads, 10–25 min

```bash
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SHORT"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SHORT_F16"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SWA" --long --prompt-file "$OUT/swa-prompt.txt"
"$PY" trainer/tools/m350_parity.py prepare --config "$CFG" --out "$SWA_F16" --long --prompt-file "$OUT/swa-prompt.txt"
for d in "$SHORT" "$SHORT_F16" "$SWA" "$SWA_F16"; do CONFIG_CHECK_ONLY=1 bash "$OUT/capture-tp2.sh" "$d"; done
pgrep -fa '[/]bin/radiance' && { echo "a Radiance server is running; ask the PM"; exit 1; }
temps && cards 0,2 "03 09"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 bash "$OUT/capture-tp2.sh" "$SHORT"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 CAPTURE_MOE_MODE=f16 bash "$OUT/capture-tp2.sh" "$SHORT_F16"
temps
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 bash "$OUT/capture-tp2.sh" "$SWA"
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0,2 CAPTURE_MOE_MODE=f16 bash "$OUT/capture-tp2.sh" "$SWA_F16"
```

How the capture works on this engine, with no engine change: keptn's `hyv4flash` declares a PERSIST tap buffer
`dbg.<key>.<layer>` behind each producer when `RADIANCE_HY4_TAPS=1` (`plugins/hyv4flash_exl3/hyv4flash_common.h`,
"debug taps"); stock's buffer probe (`core/engine_probe.cpp`) writes each buffer named in `RADIANCE_DUMP_BUF` to
`RADIANCE_DUMP_DIR/<step>-<phase>-<name>.bin` at `log: trace`, from rank 0 after the step. The KLD-record mode
(`kld-record`, `kld-corpus`) prefills the one prompt, writes the engine's log-probabilities and exits; it also turns off
stock's step issued ahead (`engine.cpp`, `step_loop`), so the probe reads the prefill's own values. All twelve tap keys
the harness reads exist in r3.2 with the dtype and width it parses (BF16 streams, F32 router logits and weights, I32
ids); with the loop off they are copied at the producers the harness expects.

The script copies Gate 1's recipe (`out/keptn-port/scripts/tp2-m350-nospec.yaml`: kernels
`libr4d_hy4flash,libavx,exl3i`, `kv-cache-dtype: bf16`, `expert-pin-top: 0.62`, host pool 26000 MiB), sets
`max-num-batched-tokens` to the row cap (256 short, 1024 SWA) and `max-num-seqs: 1`, turns off the prefix cache,
sets `RADIANCE_HY4_ENGRAM_EPS=f32`, unsets every loop variable, checks keptn is at `8452620`, runs
`radiance --check` (it rejects unknown keys), refuses to start next to a running Radiance, checks the buses and has a
30-minute TERM timeout. Each load took about 1 minute in Gate 1 with a warm page cache; budget 3–6 minutes a capture.

The `*-f16` captures set `EXL3I_MOE_MODE=f16`. keptn's exl3i picks int8 activations for long routed launches by
default (`plugins/exl3i/moe.c`, `moe_auto_pick`); f16 turns that off. The served-vs-f16 distance is the engine's own
arithmetic floor and the int8-activation effect that plan M3.6 asks for; `compare --floor` uses it to set the limits.
Dense A8 (from 512 rows of one weight) has no switch, so it is off at 256 rows and may be on in both SWA captures.
If the 1,024-row capture runs out of VRAM at load (the full tap set adds a PERSIST arena of about 6 GiB at 1,024
rows), re-run it with `PIN_TOP=0.5`: host-tier experts are copied to VRAM and run on the GPU, so placement does not
change the numbers.

## (d) GPU lane: layer-wise parity with negative controls on HIP 0, 20–40 min

```bash
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SHORT" --floor "$SHORT_F16" --layerwise
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_parity.py compare \
    --config "$CFG" --out "$SWA" --floor "$SWA_F16" --layerwise
```

The short run stages one layer at a time and feeds it Radiance's previous BF16 residual. The trainer picks its own
routes; all 41 MoE routers must pass on logits, top-k overlap and common-expert weights. Only the layer-11 expert
isolation probe uses Radiance's routes, after its router passes (logged in `parity.json`). The short row checks every
layer's residual and update, sub-block taps on layers 0, 1, 2, 5, 11, 21, 31 and 41, and the head (KL and top-1).
Four negative controls must fail their gate: transposed down, swapped gate/up, wrong expert, perturbed norm. The long
run stages the sliding-window layer only and checks its attention update past token 512, with the disabled-window
control.

**Limits (re-derived for this engine).** Neither stock v2.4.1 nor keptn r3.2 publishes a layer-level Hy4 parity
figure (stock ships no Hy4 architecture; the old 0.041 came from the fork's tiny `mini6` test models against HF bf16).
Each limit is now max(2 × the engine's own floor from `--floor`, a provisional figure from keptn's docs):

| Quantity | Provisional | Source |
|---|---|---|
| tap rel-L2 (residual, norm, MoE output, final hidden, router logits and weights) | 2^-7 = 0.0078 | keptn `plugins/exl3i/README.md` "Numerics": device within one bf16 ulp of the largest output, max\|ref\|/128 |
| update rel-L2 (residual, Engram, attention, FFN, SWA tail) | max(tap, 2 × BF16 endpoint floor) | the subtraction amplifies BF16 rounding; computed per tensor |
| head mean KL | 1.28e-3 | a tenth of m350's own KL against HF bf16 (0.01278, keptn's model card, TP2, bf16 KV) |
| head top-1 | ≥ 98% (or 1 − 2 × the floor's misses, if lower) | about 5 near-tie flips in 255 rows |
| router top-k overlap | ≥ 97% (or 1 − 2 × the floor's misses) | near-tie routes |

`parity.json` records every floor (`engine_floor`), each limit used, `calibrated: true` when `--floor` was given, and a
warning if the engine's own KL floor is above a tenth of m350's quantisation KL. Without `--floor` the run is
provisional. Do not relax a failing gate before locating the difference.

Memory: the parity backend (`_build_backend(..., "parity")`) loads no decoder layer up front; the loop loads one
layer, stages its packed expert banks on the first decode, checks it, then releases the banks and replaces the layer
before the next (up to 2026-12-03 10:08 the build loaded layers 11–41 and staged their 52 GB of banks, which ran out of
memory partway through the build). The harness stops if any bank is still staged before a layer or if staging ever exceeds one
layer's banks; `parity.json` records `staged_expert_bytes` per layer and `peak_staged_expert_bytes`. Largest packed
layer 1.90 GB, the shared decoded bank 7.25 GB, the FP32 head and BF16 embedding under 2.5 GB, about 0.33 GB of dense
weights per layer. Measured 2026-12-03 on HIP 0 (parity-fix, `out/parity-fix/`): short 11.96 GB reserved peak (1.90 GB staged), long 11.58 GB (1.22 GB staged). Long run passed (tail 0.0088 vs 0.059; disabled-window control rejected). Short run: all four controls rejected and the head passed (KL 1.3e-4, top-1 100%), but layer 0's residual (0.014) and the `mlp_out` tap on layers 0 and 1 (0.030, 0.018) exceed 2^-7; `mlp_out` sits at 0.013–0.030 on every detail layer and only layers 0–1, whose engine floor is near zero, fall back to 2^-7. Open: locate that FFN-output difference before relaxing anything. The first load hashes the 139 GB file (several minutes); later runs reuse the marker.

## (e) GPU lane: local T=3 train and decode check on HIP 0, 5–15 min

```bash
temps && cards 0 03
flock -x "$LOCK" env HIP_VISIBLE_DEVICES=0 "$PY" trainer/tools/m350_train_check.py \
    --config "$CFG" --local-capture "$SHORT" --passes 3 \
    > "$OUT/train-local-$STAMP.jsonl"
```

Initialised T=1 against an independent traversal, a T=3 warm-up, then a profiled and an unprofiled T=3 step on layers
11–20 with the real frozen head and the captured post-Engram anchor (`$SHORT`'s served capture). Reports peak Torch
allocated and reserved memory and full-hit decode time over five 512-expert leases on layer 11.

Expert banks are leased per layer visit. Layers 11–20 hold 14.4 GB of packed banks (1.29–1.60 GB a layer); staged all
at once they plus the 7.25 GB decoded bank, the 1.48 GB FP32 head and 3.3 GB of dense weights left about 4 GB on the
card. The local check now sets `rad_expert_stage_gb` to 4 (`--stage-gb` overrides): a decode leases the layer's
gate/up and down banks, evicting the least recently leased banks past 4 GB; an evicted bank keeps a pinned host copy
(14.4 GB of host RAM here) and comes back with one host-to-device copy. The JSON line reports
`peak_staged_expert_bytes`, `expert_stage_count`, `expert_stage_bytes_total` and `expert_stage_host_seconds` next to
the Torch peaks; re-staging is outside the decode timing. Measured 2026-12-03 on HIP 0 (161 tokens): passed; 19.51 GB reserved, 16.79 GB allocated, 3.88 GB staged at peak; T=1 bit-exact; 313 bank stages (227 GB host-to-device, 11.8 s host time) over the run; 28 tok/s and decode share 0.31 are diagnostic only (re-staging is in the step time). The full-model MI300X configuration leaves
`rad_expert_stage_gb` unset: every bank stays resident once leased (52 GB for layers 11–41), as before.

## MI300X pilot preflight after local M3

Inside the configured ROCm container, use the staged RAD, pinned tokenizer and data. Use the production 32,768-token accumulation budget and per-document checkpointing.

```bash
findmnt /scratch
PILOT=/scratch/loop-pilot
cd "$PILOT/repo"
PY="$PILOT/.venv/bin/python"
CFG="$PILOT/out/m350-gates.json"
DATA="$PILOT/data/shards"
ANCHORS="$PILOT/anchors-m350"
LOCK="$PILOT/heavy.lock"
export RAD_M350="$PILOT/weights/hy4-flash-exl3-v3-m350.rad"
export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR="$PILOT/triton-cache"
"$PY" - "$CFG" <<'PY'
import json
import os
from pathlib import Path
import sys

cfg = json.loads(Path("trainer/configs/hy4-flash-m350-mi300x.json").read_text())
cfg.update(rad_path=os.environ["RAD_M350"], rad_expert_decode="triton")
Path(sys.argv[1]).write_text(json.dumps(cfg, indent=2) + "\n")
PY
flock -x "$LOCK" "$PY" -m loop_trainer.cli cache \
    --config "$CFG" --data "$DATA" --cache-dir "$ANCHORS"
flock -x "$LOCK" "$PY" trainer/tools/m350_train_check.py \
    --config "$CFG" --data "$DATA" --cache-dir "$ANCHORS" --tokens 32768 --passes 3 \
    > "$PILOT/out/train-m350-preflight.jsonl"
```

Full-model T=3 memory under 128 GB, decode share under 10%, and unprofiled rate at least 200 tok/s can only be established on the MI300X. Allow 10–20 min for the train probe after cache preparation. Free-running parity remains available via `compare` without `--layerwise` on the MI300X for the short capture only.

At 512 hits, packed reads plus BF16 output total roughly 9 GB per visit. The MI300X's roughly 5 TB/s bandwidth puts the ideal traffic floor near 1.8 ms, so 5–7 ms is a target for that card, subject to LDS, butterfly and launch costs. The R9700's roughly 0.64 TB/s gives a full-hit traffic floor closer to 14 ms. At 16 documents and the prior upper estimate of 139 visits per document, 5–7 ms adds about 11–16 seconds to the earlier 24–50-second step-scale estimate, for roughly 35–66 seconds or 500–940 tok/s. That is a planning range, not a benchmark. The 200 tok/s floor is about 164 seconds per 32,768 tokens. The 10% decode-fraction gate still needs measurement and may be harder to hit than the stop-rate floor. The paired decode bank is reused when checkpoint replay and backward request the same hit set before another layer overwrites it.
