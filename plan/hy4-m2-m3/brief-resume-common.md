# Resume after the engine move (2026-12-03, ~9:45 AM CT) — read with brief-common.md

- **Gate 1 passed** on the new engine: stock Radiance v2.4.1 (`/run/media/adam-zhang/LAB/Projects/Radiance/build/bin/radiance`,
  read-only) + keptn's plugin r3.2 with our loop, committed locally in `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn`
  on branch `hy4-loop/port-r3.2`, commit **`8452620`** (base tag `exl3-2.4.1-r3.2`, `6e3f284`). Plugin home
  `keptn/.home` (loop) and `keptn/.home-stock` (pristine). Build dir `keptn/build-hy4loop` (ROCm core-10.2; the SDK
  prefix `keptn/.sdk`; see `out/keptn-port/make-sdk.cmake`, `make-homes.sh`, `PORT.md`).
- Known-good server recipe: `out/keptn-port/scripts/gate1-keptn.sh` (+ `tp2-m350-nospec.yaml`, `-loop.yaml`; env from
  `plan/hy4-serve-g0/out/m1-runner/scripts/env.sh` = core-10.2), `RADIANCE_HY4_ENGRAM_EPS=f32`, `HIP_VISIBLE_DEVICES=0,2`
  after checking HIP 0,2 = buses 03,09. Speeds: 69.4 tok/s T=1, 54.7 T=2, 47.2 T=3.
- **Retired:** Code000's fork (`engine/`, `c9e9`, `de153052`, `core-10.1`, `fork-tp2-*.yaml`). Nothing you deliver may
  reference it except as history. Do not read or link its build.
- KV cache stays **bf16** (`kv-cache-dtype: bf16`); the loop is untested with r3.2's i8 KV — never enable it.
- **Lanes now:** the PM is running the M2 re-check on the GPUs (HIP 0+2) under the heavy lock until ~10:15 AM CT. You
  are desk-only: no GPU, no servers. Any CPU-heavy step (builds, big data rebuilds, long test suites) runs wrapped in
  `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock` (it waits
  for the GPU job; CPU and GPU never overlap), `-j32` when you hold it. Drive temps first; pause at 81°C.
- Agents are Claude Opus. Work in your worktree; no commits (the PM commits after review).
