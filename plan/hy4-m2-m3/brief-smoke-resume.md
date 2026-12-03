# Brief: m3-smoke resume (Opus) — finish the Qwen smoke train and the m350 layer smoke on GPU

Read `brief-common.md`, `brief-resume-common.md` (ignore its "PM is running M2" line: M2 finished at 9:58 AM CT and
**you now hold the GPU lane**), then your original `brief-smoke.md`. Your earlier run was stopped by the owner's
"Stop all" part-way (smoke train at about step 365 with loss falling). Look at `out/m3-smoke/` (logs, runs,
scripts, data, qwen-smoke.json) and `trainer/.venv` to see exactly what is done; reuse it; do not redo finished work.

- GPU: **one** card, HIP 0 or HIP 2 (check idle, bus 03 or 09; never HIP 4). Wrap every GPU step in
  `flock -x /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock`.
  Desk agents (m3-triton, m4-prep) may queue CPU-heavy steps on that lock; release it between distinct steps.
- If any step needs Radiance (teacher data), use the new engine as in `brief-resume-common.md`, never the fork.
  Prefer the trainer's own/stub data for the Qwen smoke if that avoids a server.
- Deliver steps 2 and 3 of `brief-smoke.md` (loss falls; checkpoint/kill/resume continues the curve; export and
  re-load round trip identical; T in {2,3}; memory and step time; m350 layer 11 forward+backward on one card with
  decode ms per layer visit and peak memory). Stop rules as there (4 h GPU total). No commits.
- Report: `out/m3-smoke/README.md` and the 10-line format.
