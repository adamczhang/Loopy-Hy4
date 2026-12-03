# Recommendation: the cheapest way for agents to run the Hy4 pilot on their own

Read 2026-12-02. Evidence: `autonomy.md`, `free-credits.md`, `notes/`. Pilot size for budgeting: **10-15 GPU-hours** (this
brief). REPORT 5.2's own estimate is lower, 4.5 h central and 8.5 h pessimistic on an MI300X. Pilot cash cap: **$40** (REPORT 5.2).

## Top 3 fully autonomous paths

| # | Path | $/h | Cash for 10-15 h | Hard cap | Why / risk |
|---|---|---|---|---|---|
| **1** | **AMD Developer Cloud, 1x MI300X 192 GB, on the $100 AMD credit** | credit (DO rate $2.59; a 3rd-party saw $1.99) | **$0** (the credit covers 38-50 h) | Watchdog only. What happens at zero credit is not documented; assume it bills the card | Free, same machine and disks as #2 (720 GiB + 5 TiB). Risks: approval at AMD's discretion (~3 business days); **expires 30 days** after deposit, so apply only when P3 passes; not confirmed that an ADC token works on `api.digitalocean.com` (the first agent call tests it read-only) |
| **2** | **DigitalOcean GPU Droplet, 1x MI300X, ATL1** | **2.59** | **$26-39** (REPORT central: $12) | Watchdog plus a **$50 prepayment** (raises the trust tier so GPU limits unlock without a ticket). Postpaid, no provider cap | The cheapest paid MI300X, with disk included. The same `doctl` scripts as #1, so it is #1's automatic fallback. Risks: MI300X only in ATL1 (one report of no regions shown); billing continues while powered off, so the watchdog must **delete** |
| **3** | **Hot Aisle, 1x MI300X VM** | 2.99 | **$30-45** | **Yes, prepaid**: buy exactly the cap ($45). At the minimum balance the VM and its data are deleted | The only MI300X with a provider-side hard cap. Risks: data loss at $0 (the watchdog copies results out long before); each top-up is a Stripe link a human pays; a purchase may need approval |

**H200 fallback** (if the FP8 conversion or Triton fails on ROCm, REPORT 5.4): **RunPod Community H200 $3.59** → $36-54 plus
about $1-2 of network volume. Prepaid, and at $0 the pods stop. Use a network volume, because pods without one are
terminated. Vast.ai single H200 ($3.95 verified, snapshot) is next; Vast stays capped only if **no card is saved**.

## What the owner does (path 1, with path 2 ready as fallback): 6 one-time actions

1. **Create an AMD AI Developer Program account** (free) at the time the PM says the trainer passed P3.
2. **Submit the Free Cloud Credit form** (My Benefits → Free Cloud Credit). Agents draft the project text; the owner sends it.
3. **On approval (~3 business days): activate the AMD Developer Cloud account** from the email link and **add a card**
   (required). Optional: set a billing alert at $40 in the console.
4. **Create two API tokens** in the cloud console (API → Generate New Token), custom scopes, shortest expiry offered:
   - *Control token* (stays on the owner's PC): `droplet:create`, `droplet:read`, `droplet:delete`, `ssh_key:create`,
     `ssh_key:read`, `ssh_key:delete`, `sizes:read`, `regions:read`, `image:read`, `actions:read`, `billing:read`
     (https://docs.digitalocean.com/reference/api/scopes/).
   - *Kill-switch token* (placed on the GPU machine): `droplet:read`, `droplet:delete` only.
5. **Paste each token into the secure card** when an agent opens it. Never paste one in chat.
6. **After the run, revoke both tokens** in the console. The agent sends a reminder.

Fallback path 2 adds: create a DigitalOcean account, add a card, make a $50 prepayment, and create the same two tokens.
That is 4 actions. Path 3 adds: a Hot Aisle sign-up, a $45 Stripe credit purchase, and an API token. No path needs KYC,
a phone check or a quota ticket.

**Expected cash after credits:** pilot **$0** on path 1. $26-39 if AMD refuses (path 2). The $40 cap holds on every
path except the H200 pessimistic end ($54), where the watchdog stops at $40 anyway.

## Safety design the agents will use

- **Cap.** Pilot cap $40 cash, or $40 of credit, which leaves $60 of AMD credit for later. **Teardown triggers at $36**,
  keeping 10% for copy-back and the 5-minute minimum. Spend is the larger of (listed rate × time since the API's
  `created_at`) and the provider's own figure (DO `GET /v2/customers/my/balance`, RunPod `runpodctl user`,
  Vast `show user`, Hot Aisle `/teams/{team}/balance/`). On prepaid providers, deposit only the cap. On
  postpaid DO, the watchdog is the cap and the $50 prepayment and billing alert are backstops.
- **Watchdog** (on the owner's PC, a user-level timer every 5 min, independent of any agent session). It tears down when:
  - spend ≥ $36;
  - training has not started within 3 h of creation, or steps 1-10 run below 200 tok/s (REPORT 5.2);
  - GPU utilisation < 5% and no new log line for 30 min, after setup;
  - the wall clock passes 1.5× the planned hours;
  - the box has been unreachable for 30 min.
  Teardown means a final rsync of the adapter, checkpoints and logs with sha256 checks, then **delete** (never just power
  off). It then lists instances, volumes, snapshots and IPs tagged `hy4-pilot` and deletes any leftovers, and reads the
  final balance.
- **Dead-man switch on the box:** a timer set at 1.5× the planned hours calls `DELETE /v2/droplets/{own id}` with the
  kill-switch token, so the machine dies even if the owner's PC or network goes down.
- **Results never wait for the end:** rsync to `LAB/Projects/hy4-loop-adapter/runs/<run>/` every 30 min.
- **Heartbeat every hour** (plus start, finish and failure) to the PM: instance id, uptime, spend vs. cap, balance,
  step, tok/s, ETA (CT), and local drive temps.
- **Token handling:** the token comes only through the secure card (`request_secret`, `delivery: "file"`) and goes
  into a 0600 file in tmpfs (`/run/user/1000/hy4-cloud/`). It is read only inside each command
  (`DIGITALOCEAN_ACCESS_TOKEN="$(cat "$f")" doctl …`, never `doctl auth init`, which writes a config file).
  - Subagents get the path of a wrapper script, never the token.
  - It is never in briefs, plan files, logs, shell history or git. Logs are redacted for `dop_v1_`/`rpa_`-style
    strings, and a secret scan runs before any commit.
  - The control token never goes on the rented machine; only the delete-only kill-switch token does.
  - Both are revoked after the run.
