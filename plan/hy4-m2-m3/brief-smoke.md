# Brief: m3-smoke (Opus) — first real training on ROCm (plan.md M3 steps 1-3)

> **Superseded in part (2026-12-03 afternoon):** the engine is now stock Radiance 2.4.1 + keptn r3.2 and all agents are Opus (see `brief-common.md` "Engine and state" and `plan.md`). Any fork path, `de153052` or Codex mention below is historical; the PM's resume message gives the current task.

Read `brief-common.md` in this folder first. Outputs: `plan/hy4-m2-m3/out/m3-smoke/`. You hold the GPU lane once the
PM's m350 hash job releases the heavy lock (just wait on the lock). Lane rules as in brief-common; use **one** R9700
that is idle, **HIP 0 or HIP 2** (owner's preferred pair; TP2 = HIP 0+2, TP4 = HIP 0-3), never HIP 4 (iGPU); check `rocm-smi`/`amd-smi` before choosing.
No commits; code fixes you need go in your own notes as proposed diffs, or ask the PM.

1. ROCm PyTorch venv **inside the repo** at `trainer/.venv` (git-ignored; caches under `trainer/.cache`, never the
   home folder): torch 2.15.0+rocm10.2 and Triton 3.9.0 per `plan/archive/hy4-loop-build/out/inputs/rocm-local.md`;
   never set `expandable_segments` (pytorch #204212). Record exact versions and the install commands.
2. Qwen2.5-0.5B smoke train on that card with the trainer as it is on `main` (`d000202`): model
   `/run/media/adam-zhang/SERVE/models/hf/Qwen/Qwen2.5-0.5B-Instruct` (read-only). Use the trainer's Qwen config and a
   small data set from `loop_data/` scripts on Qwen (or the trainer's stub data if the scripts need Radiance; say which).
   Show: loss falls over a few hundred steps; checkpoint at N, kill, resume, and the loss curve continues; export the
   adapter and re-load it (round trip identical); T sampled from {2,3} works; memory and step time.
3. The m350 RAD path on GPU, smoke only (not full parity): load the m350 base with `--verify-rad-sha256` **off** (the
   PM is hashing it now; the marker will exist), run layer 11 forward and backward on the card for a 256-token row, and
   report decode ms per layer visit and peak memory. If one card can't hold what it needs, say what it would take.

Stop rules: 4 h of GPU total; stop and report on any ROCm failure (note it; the pilot's first hour checks the same
things on MI300X). Report: `out/m3-smoke/README.md` (versions, loss curve numbers, resume and export results,
decode timings) and the 10-line format.
