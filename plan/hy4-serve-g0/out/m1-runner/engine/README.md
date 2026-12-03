# Engine (Code000 fork) builds and u3 checks — 2026-12-03, m1-runner

Repo: hy4-loop-adapter/engine (clone of RadianceHy4Flash; push URL disabled; /engine/ in .git/info/exclude).
Branches: hy4-loop/base-855f2b6b (engine/build), hy4-loop/base-c9e93c74 (worktree engine/.worktrees/c9e9, build there).
Build: scripts/build_engine.sh (ROCm 10.1, g++-14, Release, RAD_BUILD_TESTS=ON, -j32, own CCACHE_DIR under .cache/ccache).
Runs: scripts/fork_run.sh, u3 TP2 HIP 0+2, Code000 probe copy (c1,c8,greedy) + prompts-g0 + tok/s; compare: scripts/compare_ref.py.

| | 855f2b6b | c9e93c74 | Code000 binary (ref) |
|---|---|---|---|
| build | rc 0, 1302 steps, 192 s | rc 0, 979 steps, 167 s | — |
| config | code000-tp2-nospec-u3.yaml | …-c9e9.yaml (kernels libr4d -> libr4d_hy4flash) | measure-308 |
| load / starts / crashes | 26.8 s / 1 / 0 | 26.3 s / 1 / 0 | 26.8 s / 1 / 0 |
| GREEDY sha vs s2-ns-A3 | 4 of 4 | 4 of 4 | 4 of 4 |
| g0 text+tokens+logprobs vs ref | 5 of 5 | 5 of 5 | — |
| c1 tok/s (ms/step) | 78.2 | 70.0 (14.1) | 80.1 (ref file 82.1) |
| c8 tok/s | 345.0 | 348.7 | 344.4 (ref file 356.6) |
| ours 1 / 8 clients tok/s | 80.1 / 442.8 | 65.7 / 464.3 | 80.2 / 479.7 |

c9e93c74 with the old config (kernels: libr4d) fails in 2 s: 'libr4d' is no library there (renamed at c9e93c74),
gemm_nt_q has no kernel -> smoke-c9e93c74-try-oldcfg/. Single-stream decode at c9e93c74 is ~10-15% slower than
855f2b6b in this one sample each (c1 70.0 vs 78.2-80.1); c8 is level. Not repeated.
