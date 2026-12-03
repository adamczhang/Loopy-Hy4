# DigitalOcean Hy4 pilot controller

The PC controls one ATL1 `gpu-mi300x1-192gb` Droplet on the Ubuntu 24.04
`gpu-amd-base` image. Mount the included `DOSCRATCH` volume at `/scratch`
and require 600 GB free. The Droplet price includes the 5 TiB scratch.
[Image](https://docs.digitalocean.com/products/droplets/details/images/) ·
[Shape](https://docs.digitalocean.com/products/droplets/details/features/) ·
[Scratch](https://docs.digitalocean.com/products/droplets/how-to/gpu/use-scratch-disk/)

- **Lifecycle.** Prepare → launch → provision → preflight → detached train →
  sync and teardown. Save create intent, reserve budget, then make a single
  create request. The run has its own API tag and uses the same unique name for
  the SSH key because the API cannot tag keys. Cleanup deletes known IDs and
  resources bearing the exact tag. It requires three clean observations and,
  for ambiguous creates, 30 minutes of uninterrupted clean sweeps. Retain the
  SSH identity and reservation until verified absence. [Tag API](https://docs.digitalocean.com/reference/api/reference/tags/)
- **Leases.** A persistent and enabled user watchdog from the main checkout runs under a sleep
  inhibitor and reattaches to saved state on reboot. A cloud-init boothook
  initializes the host timer before SSH and on every reboot. The timer deletes
  its own Droplet at the absolute deadline or after 30 minutes without a
  pulse. Only the kill token appears in user-data. DigitalOcean exposes that
  payload via guest metadata and cloud-init can cache it locally. This is an
  accepted risk for the delete-only token, which the owner revokes after
  cleanup. The active host copy is root-only, mode 0600 and on tmpfs. The PC control token
  stays on the PC in a durable 0600 file. [Boot timing](https://docs.cloud-init.io/en/25.1/explanation/format.html) ·
  [Metadata](https://docs.digitalocean.com/products/droplets/how-to/access-metadata/)
- **Budgets and stops.** The watchdog runs every five minutes, logs hourly,
  syncs every 30 minutes and stops at 90% of the run cap, the wall deadline,
  three hours without a completed step, 20 minutes of GPU idle with 30
  minutes of log silence after loading, the first ten steps below 200 tok/s,
  or no step in 30 minutes (45 minutes for the first detached step). Unreachable
  and failed jobs also stop. The ledger reserves up to $50 per attempt and
  limits pilot and project totals to $100 and $350. An explicit one-time
  initialization creates `state/ledger.json`. Missing or invalid ledger data
  blocks admission. Full budget requires a verified checkpoint at step 150
  or later. Spend uses the larger of elapsed-rate estimates and comparable
  provider usage.
- **Artifacts.** The private `state/runs/<id>/` directory stores
  configuration, state, logs, inputs and outputs. The pinned ROCm environment
  checks the kernel, PR T=1 parity, T=3 init, memory fit and measured throughput.
  The first ten measured steps count toward the pilot. The trainer runs
  `--steps 1200 --stop-after 150`, intentionally leaving LR at about 97% of
  peak at step 150. It publishes checkpoints atomically every
  25 steps, exports the final adapter before success, and writes hashes on
  the host. The receiver verifies checkpoint and adapter hashes before use.
