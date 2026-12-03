# Run the Hy4 MI300X pilot on DigitalOcean

Use the `cloudops` checkout, the approved Hy4 trainer and the pilot shard set
with its exact tokenizer assets. The scripts use the DigitalOcean v2 API through
the Python standard library. No provider-side action was performed during
implementation.

## Owner setup

1. Create a DigitalOcean account and team, add a card, and make the one-time **$50**
   prepayment. Tier 2 includes one GPU Droplet, subject to regional capacity.
   Usage is postpaid and continues until the Droplet is deleted.
   [Payment](https://docs.digitalocean.com/platform/billing/pay-bills/) ·
   [GPU quota](https://docs.digitalocean.com/platform/resource-limits/) ·
   [Pricing](https://docs.digitalocean.com/products/droplets/details/pricing/)
2. Create two **custom-scope** tokens in API → Generate New Token. Set expiry
   later than the deadline with enough time to verify cleanup. Use a team
   dedicated to this pilot where practical because Droplet delete access is
   team-wide.
   - PC control token permissions are `droplet:create`, `droplet:read`,
     `droplet:delete`, `ssh_key:create`, `ssh_key:read`, `ssh_key:delete`,
     `block_storage:read`, `block_storage:update`, `block_storage:delete`,
     `regions:read`, `sizes:read`, `actions:read`, `image:read`,
     `snapshot:read`, `vpc:read`, `tag:create`, `tag:read`, `tag:delete`, and
     `billing:read`. Add `image:delete`, `snapshot:delete`,
     `block_storage_snapshot:read`, `database:read`, and `database:delete` so
     the sweeper can remove resources of those types if they carry the exact
     run tag. Read/update dependencies are DigitalOcean's
     scope prerequisites. [Create scopes](https://docs.digitalocean.com/reference/api/scopes/droplet/create/) ·
     [Block storage scopes](https://docs.digitalocean.com/reference/api/scopes/block_storage/delete/) ·
     [Tag API](https://docs.digitalocean.com/reference/api/reference/tags/) ·
     [Scope reference](https://docs.digitalocean.com/reference/api/scopes/)
   - Host kill token permissions are `droplet:delete` and `droplet:read`,
     with the required read scopes selected by the console
     (`regions:read`, `sizes:read`, `actions:read`, `image:read`,
     `snapshot:read`). [Delete scope](https://docs.digitalocean.com/reference/api/scopes/droplet/delete/) ·
     [Read scope](https://docs.digitalocean.com/reference/api/scopes/droplet/read/)
3. Provide both tokens through secure cards using file delivery. Keep them
   owned by the PM agent's operating-system user and mode 0600. The PC control
   token file must survive reboot, on the mounted project drive. The kill token
   can use a local runtime file. Pass only file paths on the command line.
The PM runs the absent-target DELETE checks during day-of account setup.
The command first verifies each probe target is absent and creates no
resources. Confirm DigitalOcean checks authorization before returning
absence. The public API reference leaves that ordering unspecified.
[Droplet delete](https://docs.digitalocean.com/reference/api/reference/droplets/) ·
[SSH key delete](https://docs.digitalocean.com/reference/api/reference/ssh-keys/)

## PM agent commands

Use the **main checkout after merge** on the owner's Linux PC. For a brand-new
project, initialize the durable ledger once.

```bash
cd /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
python3 cloud/controller.py --init-ledger
```

Keep `state/ledger.json`, `state/ledger.initialized` and run metadata together
in the project backup. Exclude `state/secrets/` and live SSH private keys from
that backup. If the ledger is missing, invalid or disagrees with run history,
restore the state from a verified backup before launching.
The initialization flag will refuse an existing marker or run history.

Set `shards`, `tokenizer_dir`, `control_file` and `kill_file` to the four
approved paths. Keep this machine awake and networked
through teardown. The watchdog is a persistent, enabled user-systemd service. It
reattaches from saved state after reboot and holds a sleep/idle/lid inhibitor
until cleanup verifies. Use the existing linger setting. The checkout uses `rsync`, OpenSSH, Git and Python ≥3.11. An AMD driver comes
with `gpu-amd-base`. The scripts install Docker and rsync on the Droplet if
needed. [AMD base image](https://docs.digitalocean.com/products/droplets/getting-started/recommended-gpu-setup/)

```bash
set -euo pipefail
umask 077
findmnt --mountpoint /run/media/adam-zhang/LAB
cd /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter
test "$(loginctl show-user "$(id -u)" -p Linger --value)" = yes
command -v python3 ssh ssh-keygen rsync git systemd-run systemd-inhibit
py=$(command -v python3)
controller="$PWD/cloud/controller.py"
run_id="pilot-$(date -u +%Y%m%d-%H%M%S)"
runs="$PWD/state/runs"
run_dir="$runs/$run_id"
: "${shards:?}" "${tokenizer_dir:?}" "${control_file:?}" "${kill_file:?}"
shards=$(realpath "$shards")
tokenizer_dir=$(realpath "$tokenizer_dir")
control_file=$(realpath "$control_file")
kill_file=$(realpath "$kill_file")
install -d -m 0700 .cache state/secrets
persistent_control="$PWD/state/secrets/$run_id.control"
install -m 0600 "$control_file" "$persistent_control"
control_file="$persistent_control"
"$py" "$controller" --control-file "$control_file" --kill-file "$kill_file" --check-delete-scopes
"$py" - "$shards" "$tokenizer_dir" ".cache/$run_id.json" <<'PY'
import json, sys
from pathlib import Path
config = json.loads(Path("cloud/config.example.json").read_text())
config.update(shards=sys.argv[1], tokenizer_dir=sys.argv[2])
Path(sys.argv[3]).write_text(json.dumps(config, indent=2) + "\n")
PY
"$py" "$controller" "$run_id" prepare ".cache/$run_id.json"
"$py" "$controller" --control-file "$control_file" "$run_id" install-watchdog
for attempt in {1..20}; do
  test -s "$run_dir/watchdog.log" && break
  sleep 1
done
test -s "$run_dir/watchdog.log"
test "$(systemctl --user is-enabled "hy4-watch-$run_id.service")" = enabled
systemctl --user is-active --quiet "hy4-watch-$run_id.service"
systemd-run --user --unit="hy4-run-$run_id" "$py" "$controller" \
  --control-file "$control_file" --kill-file "$kill_file" "$run_id" run
```

`run` invokes `launch`, `provision`, `preflight` and `train` in order.
`launch` checks the provider quote and delete scopes, reserves budget in
`state/ledger.json`, registers the unique run tag and ephemeral SSH key, and
submits the Droplet create exactly once. An early cloud-init boothook installs
the kill token and starts the host lease each boot, independently of SSH or
the PC. The first SSH connection records the host key and confirms the timer
and metadata ID. Launch requires the persistent, enabled, active watchdog
unit generated for that run. It starts the controller from the main checkout.

**Accepted risk.** Guest processes that can reach DigitalOcean's metadata
service, including networked provisioning containers, can read the kill token
from user-data. Cloud-init also caches the payload on disk. The token has
Droplet delete permission and its required read scopes across the dedicated
team. Revoke it after verified teardown. The active token file on the guest
is root-only and in tmpfs. [Boot hook](https://docs.cloud-init.io/en/25.1/explanation/format.html) ·
[DigitalOcean metadata](https://docs.digitalocean.com/products/droplets/how-to/access-metadata/)

`provision` mounts the preformatted 5 TiB scratch,
sets up the AMD ROCm 7.2.4/PyTorch 2.9.1 runtime, checks the FP8 kernels and
builds the cache. `preflight` runs PR T=1 parity and executes the first
10 real steps on a fresh pilot, which also exercises T=3 init and validates
memory fit and throughput. `train` resumes from the measured checkpoint
in a detached systemd unit. The pilot is the first 150 steps of the
1,200-step schedule, so its learning rate at step 150 is intentionally about
97% of peak.

Check progress and results below. The watchdog records local hourly spend,
balance, ETA and drive temperatures. It syncs every 30 minutes while the host is
reachable. GPU idle requires at least 20 minutes of low utilization and 30
minutes without new log output, after model loading. The detached trainer
gets 45 minutes for its first step and 30 minutes between later steps.

A final bounded transfer runs before the PC sweeper deletes by known ID and
run tag. Three clean API observations at least 30 seconds apart are required.
Ambiguous creates also require 30 minutes of clean observations before exit.
On the host, a minute timer deletes the Droplet after 30 minutes without a PC
pulse or at the absolute lease deadline. Pulse age and expiration survive
guest reboot. The host lease requires the guest to reach cloud-init and the API
to accept deletion. A wedged guest and a simultaneously unavailable PC remain
outside these guarantees.

```bash
journalctl --user -u "hy4-run-$run_id.service" -u "hy4-watch-$run_id.service" -n 30 --no-pager
tail -n 20 "$run_dir/watchdog.log"
cat "$run_dir/state.json"
```

Completion has `phase=deleted`, `stop=completed` and `final_sync_ok=true` in
the state file. Confirm the adapter and sidecar hashes on the receiver.

```bash
(cd "$run_dir/artifacts/adapter-150" && sha256sum -c SHA256SUMS)
```

The final adapter, optimizer checkpoints, runtime digest, manifest and logs
are under `artifacts/`. For an immediate checkpoint copy or an early stop,
use the respective command below. Leave the watchdog enabled during cleanup.
The PC watchdog restarts automatically after reboot while the LAB mount and
valid control file are available. `sweep` retries the same run-scoped cleanup
without repeating a create.

```bash
"$py" "$controller" "$run_id" sync
"$py" "$controller" --control-file "$control_file" "$run_id" teardown
```

After verified deletion, disable the finished unit, revoke both tokens and
clear the durable control copy and the secure-card files according to their
lifecycle. The controller deletes the local SSH identity after verification.
DigitalOcean does not support tagging SSH keys, so the account key carries
the exact unique run name. Never tag unrelated resources with the run tag.

```bash
systemctl --user disable "hy4-watch-$run_id.service"
rm -f -- "$persistent_control"
```

## Expected time and spend

| Phase | Time | Compute at $2.59/h |
|---|---:|---:|
| Setup, download, FP8 checks, cache and parity | 1–2¼ h | $2.59–$5.83 |
| All 150 steps at 500–1,000 active tokens/s, including the first ten | 1 h 22 min–2 h 44 min | $3.54–$7.08 |
| All 150 steps at the floor, including up to 6% document overshoot | Up to 7 h 14 min | Up to $18.74 |
| Final transfer and deletion | Allow 10–20 min overall, with a roughly 2½ min final copy limit | $0.43–$0.86 |

Typical estimate is about **$7–14**, or about **$25–28** near the speed floor.
The startup stop is at 3 h without a completed finite step. The sample config
sets a 13.5 h wall deadline (~$34.97 compute) and a $45 spend trigger
(~17 h 22 min at $2.59/h) for a $50 run cap. The first limit reached wins.
Spend is the larger of the rate-based estimate and the same-month provider
usage delta for the dedicated team. The compute estimate uses API creation
time and the 60-second minimum. Included scratch has zero separate volume
rate. Startup reserves the configured cap (up to $50), locks the ledger
against concurrent oversubscription and refuses to exceed $100 for pilot
attempts or $350 across the project. Verified teardown settles the reservation
at estimated or observed spend, rounded up to cents. If remaining budget
falls below $50, choose a smaller approved cap and deadline. Admission uses
current provider month-to-date usage as a floor for settled spend and adds
live reservations. Provider usage data can lag. Taxes, transfer overages and outages can affect the final bill. [Pricing and billing intervals](https://docs.digitalocean.com/products/droplets/details/pricing/)

## Resume later

Prepare a new run ID with the same trainer, training config, tokenizer and
shards. In the new run config, set `resume_run` to the previous run directory,
`resume_checkpoint` to its verified `artifacts/hy4-step-N.pt`, and `stop_after`
to the next approved endpoint, up to 1200. Attempts that start below step 150
use `budget_stage: pilot` and stop by step 150. A full-budget continuation
requires a previously verified checkpoint at step 150 or later from
`state/runs/`. Use a fresh approved deadline and remaining budget. Repeat the
command sequence starting at `prepare` with the new config. The script checks the checkpoint hash and input lineage, then
regenerates the prelude cache on the new host and measures up to 10 resumed
steps before detaching. A different shard set requires a separate training
decision.
