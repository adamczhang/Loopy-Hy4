# Cloudops review follow-up

Review baseline `37f2c77`. CPU-only verification. No DigitalOcean resources,
credentials, accounts or GPU jobs were used.

| Finding | Change and verification |
|---|---|
| H1 | Early network-stage cloud-init boothook embeds the PM-approved kill-only token and installs the timer on every boot. The persistent, enabled user watchdog loads its state and durable 0600 token after reboot, with the user manager's sleep/idle/lid inhibitor. The test executes the boothook against a sandbox and verifies deletion against a stub before SSH, then repeats the boot with the old heartbeat. Unit generation and restart attachment are tested. A real short-lived, local user-systemd inhibitor probe succeeded. |
| H2 | Pre-create the shared and unique DigitalOcean tags and submit the tagged Droplet request once with a 60-second timeout. Sweep exact tags and known IDs. SSH keys carry the exact run name since they cannot be tagged. Three clean checks are required, with 30 minutes of uninterrupted clean sweeps for ambiguous creates. Test hides an accepted create for 20 minutes, renames it, and verifies cleanup by tag. Additional tests cover HTTP 429 and an accepted delete that leaves the Droplet present. |
| M1, M6, M10 | Idle needs low GPU utilization plus 30 minutes of log silence. Model loads are exempt. The first ten measured steps determine the throughput gate. Allow 45 minutes for the first detached step and 30 minutes once training progresses. |
| M2 | Serialized reserve/settle ledger enforces $50 per attempt, $100 pilot and $350 project caps. Record comparable month-to-date provider usage and use the larger of the rate estimate and observed delta. Account-level usage can lag and can conservatively overcount overlapping attempts. |
| M3–M5 | Detached success follows final adapter export. Stop the named Docker container before stopping the unit. Trainer checkpoint writes were already atomic at the reviewed baseline. Host hashes the numbered checkpoints, rsync excludes the working checkpoint, and the PC verifies both optimizer and adapter hashes. |
| M7 | Probe DELETE on IDs already verified absent before creating any resource. The code rejects authorization or validation errors. The docs do not specify whether scope checks precede missing-target handling. Live status behavior remains an owner-setup check for the PM. |
| M8 | Replaced the remote patch with a trainer CLI option. CPU trainer tests verify stop boundaries, names, LR horizon and resume equivalence. Updated the trainer runbook to use `--steps 1200 --stop-after 150`. |
| M9 | Added the real boothook and remote shell against sandbox paths, mocked systemd and Docker, real host status parsing, quote/scope refusal, bootstrap timeout, delayed listing and teardown faults. The real provider, a physical PC reboot, and GPU behavior remain outside this CPU lane. |

Low findings L1, L2, L4–L8 are covered by the positive provider clock offset,
disabled core dumps, reboot-safe lease, local hourly balance/ETA/temperature
line, pinned pytest, extracted-tree revision fallback and telemetry validation.
The PM tails the log because no external send destination was requested.
L3 keeps per-run SSH trust on first use. The lease starts independently and
SSH carries no cloud token. Injecting a separate SSH host private key would
add another secret to guest metadata. L9 was checked against the public
upstream model listing. No weight download was performed. Pagination and
all provider consistency modes were not exhaustively simulated.

The two watchdogs cannot guarantee deletion if the guest never executes
cloud-init and the PC also cannot reach the API. User-data persistence is
the approved exception for the kill token. The account should contain only
this project's resources, and the owner revokes both tokens after cleanup.

[Cloud-init boot format](https://docs.cloud-init.io/en/25.1/explanation/format.html) ·
[DigitalOcean tag API](https://docs.digitalocean.com/reference/api/reference/tags/) ·
[Droplet REST API](https://docs.digitalocean.com/reference/api/reference/droplets/) ·
[Billing API](https://docs.digitalocean.com/reference/api/reference/billing/) ·
[Upstream FP8 model](https://huggingface.co/tencent/Hy4-flash-FP8)

## Final pass after re-check of `7c713e1`

| Finding | Resolution |
|---|---|
| N1 / M2 | Project `state/` is git-ignored and independent of the plan. The ledger requires explicit one-time initialization, rejects missing or invalid data and checks run history against restored ledger entries. The provider's month-to-date usage is an admission floor in addition to active reservations. |
| N2 | Final training export waits for the shared export lock. Periodic sync still gives up after five seconds. A real-shell test holds the lock through the periodic timeout and checks that the final export then finishes successfully. |
| N3 | Only a host-checksummed checkpoint from a prior verified run at step 150 or later qualifies for the full budget. Fresh runs and earlier resumes are pilot attempts and stop by 150. A renamed early checkpoint fails the prior run's verification record. |
| N4 | Pytest creates the required scratch directory and imports the controller in a fresh extracted source tree. |
| N5, N7 | The watchdog unit targets the main checkout and stores its marker and durable credential path under project state. Launch checks persistent enablement, the installed unit's path, active status and a recent tick. |
| N6 | Accepted the metadata-readable kill token risk for the dedicated team. The runbook specifies its delete and required read scopes and revocation after verified cleanup. |
| M7 | Added an explicit day-of command for absent-target scope probes. Live DigitalOcean authorization order remains a setup check. |

The PM confirmed the 1,200-step LR horizon. At the pilot's step-150
endpoint, an LR of about 97% of peak is intentional. The trainer runbook
documents the checkpoint as an intermediate result.
