# Archived 2026-12-03 (Hypervisor audit)

This plan is complete. It stays in place until Baseline 1 only because running and queued GPU scripts still source
`out/m1-runner/scripts` (env.sh, lib.sh, probe.py): `hy4-m2-m3/out/m4-prep/scripts/m4-gpu*.sh`,
`hy4-m2-m3/out/m4-run/tp-test/tp-test.sh`, `hy4-m2-m3/out/m2-runner/scripts/m2-keptn.sh`. At Baseline 1, with no GPU
job running: `git mv plan/hy4-serve-g0 plan/archive/hy4-serve-g0` and leave a symlink `plan/hy4-serve-g0 ->
archive/hy4-serve-g0` so those paths keep working.
