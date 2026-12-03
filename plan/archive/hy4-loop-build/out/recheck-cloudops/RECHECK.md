# Recheck: `cloudops` fixes 7c713e1 (against review of 37f2c77)

Reviewer `recheck-cloudops`, 2026-12-02. Desk review of `git diff 37f2c77 HEAD` (13 files, +862/−232). Tests ran from
`git archive HEAD` extracted to `out/recheck-cloudops/src/`, CPU only, with the trainer worktree's existing venv used
read-only (torch 2.15.0+cpu, transformers 4.57.6; no new venv). No cloud calls, no worktree edits, no commits.

**Tests**
- `cloud/tests`: **23 of 23 pass in about 9.5 s**, but only once `src/.cache` exists (see N4). On the first run in a fresh tree, **22 of 23 failed** with `FileNotFoundError`.
- `trainer/tests`: **32 of 32 pass in 3.7 s**, including the new `test_stop_after_preserves_schedule_and_resume`.
- Log: `out/recheck-cloudops/tests.log`.

**Verdict:** H1 and H2 are closed. Of the 10 mediums, 8 are closed and 2 are partly closed (M2, M7). The fixes add 1 new medium and 5 lows. No
path is left where a Droplet can bill without limit while **either** the PC watchdog **or** the box's boot lease is working.

---

## Original findings

| ID | Verdict | Evidence |
|---|---|---|
| **H1** pre-arm window | **Closed** | See H1 below. |
| **H2** ambiguous create | **Closed** | See H2 below. |
| M1 GPU-idle | **Closed** | The rule needs idle GPU **and** 30 min of log silence. Model loads are exempt. Details below. |
| M2 cumulative budget | **Partly** | `budget.py` reserves the cap before anything is created and settles afterwards. It enforces $50 / $100 / $350, serialized with `flock`, and charges the larger of the rate estimate and the provider's month-to-date usage change. **It fails open when `ledger.json` is missing** (N1). |
| M3 final export | **Closed** | `train-job` runs `export` and then `test -d adapter-$2` before the EXIT trap writes `train.exit` (remote.sh:106-107). "completed" therefore implies `adapter-150` exists on the host. A race can still undo this (N2). |
| M4 checksums | **Closed** | `save_checkpoint` stages into `TemporaryDirectory(dir=out)` and renames (artifacts.py:44). rsync excludes `tmp*/` and `hy4.pt`. The host writes `.pt.sha256` (remote.sh:129-134), and the PC drops any `.pt` that has no host sum and fails on a mismatch (controller.py:400-410). Adapter `SHA256SUMS` are verified. |
| M5 stop | **Closed** | The detached container runs as `--name hy4-train`. `stop-train` calls `docker stop -t 20 hy4-train` before stopping the unit. Tested in `test_remote.py`. |
| M6 throughput window | **Closed** | `window = rows[:10]` of the current process's log, and it is set only when `len == 10` (host.py:90, 113). The trainer's own floor uses `min(start+10, stop)`. |
| M7 delete-scope probe | **Partly** (inherent) | `DELETE` is called on `/v2/droplets/0` (with both tokens), on `/v2/account/keys/0` and on a random volume UUID, after a `GET` confirms each target is absent. 403 or 422 aborts before any resource is created. Whether DigitalOcean checks scope before the 404 is still unverified, and remains an owner-setup check (RUNBOOK says so). |
| M8 `--stop-after` | **Closed** (code) / **PM decision open** | See item 5 below. |
| M9 test coverage | **Closed** (CPU scope) | New tests cover: the exact boothook run under `sh`, the real `remote.sh` with stubbed docker and systemd, delayed listing, 429s, deletes that don't take, bootstrap timeout, and quote and scope refusal. Not covered: real cloud-init on `gpu-amd-base`, a real reboot, and a real provider. |
| M10 first-step grace | **Closed** | 2,700 s until the first detached step, then 1,800 s (controller.py:610-616). Tested. |
| Lows L1-L9 | Closed, except L3 | L3 is kept by choice: trust on first use, but SSH no longer carries a token. Shown: the clock offset (transport.py:69-75), `RLIMIT_CORE=0` with `PR_SET_DUMPABLE=0`, pinned pytest, the `inputs.json` revision fallback, telemetry shape validation, and `except Exception` in `supervise`. |

### H1: closed
- **Box arms at boot without the PC.**
  - The create body carries a `#cloud-boothook`. It writes `host.py`, `transport.py`, the timer units and the kill token into tmpfs `/run/hy4-cloud`, then runs `host.py boot`.
  - `boot` records the pulse as the PC's `started` time in durable `/var/lib/hy4-cloud/pulse`, only if no pulse is there yet. The deadline is written on every boot.
  - It then starts `hy4-deadman.timer` (lease.py, host.py:24-28).
  - Result: an untouched box deletes itself **30 min after create** through `own_id()` from the metadata service.
  - Boothooks run on every boot, and the durable pulse and `expired` marker survive a reboot. The test `test_boot_lease_deletes_without_ssh_and_survives_reboot` runs the exact payload, then wipes tmpfs, re-boots it and verifies the delete.
- **Launch is gated on arming.** `launch` reaches `launched` only after SSH confirms `systemctl is-active hy4-deadman.timer` and the metadata ID matches. Until then the PC's `bootstrap-timeout` (900 s) applies.
- **PC watchdog survives reboot.**
  - `install-watchdog` writes an enabled user unit (`WantedBy=default.target`, `Restart=on-failure`, `StartLimitIntervalSec=0`).
  - It requires linger and a control-token file that is not on tmpfs or ramfs.
  - The unit re-reads `state.json` on start, which the restart test covers.
  - After a reboot during `launching`, the watchdog fires `bootstrap-timeout`. After a reboot mid-provisioning, `no-training-within-three-hours` or `no-new-step` bounds the cost at about 3 h, since the pulse continues.
- **Sleep is inhibited.** `ExecStart` runs under `systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block` for the unit's lifetime, which ends at `watchdog.done`.
- **Remaining windows (all need two failures at once):**
  - (a) The PC is down **and** the guest never runs the boothook: an image without cloud-init, a missing `python3`, or `/run` not on tmpfs, so `set -eu` aborts.
  - (b) The PC is down **and** the kill token is revoked or expired, or the box cannot reach `api.digitalocean.com`.
  - (c) The PC is down **and** cloud-init has not yet run. That is the first minutes of boot, after which the boothook covers it.
  - Real cloud-init behaviour on `gpu-amd-base` is unverified on CPU. A one-time check on the first rental confirms it: the timer is active before any SSH work.

### H2: closed
- **Tagged create.** Shared and unique tags are registered before create. The Droplet POST carries `tags` and has a 60 s timeout. `droplet_intent` is written before the POST (controller.py:296-316).
- **Sweep** (controller.py:483-538):
  - Deletes the known ID, plus any Droplet listed by name **or** unique tag.
  - Reads `/v2/tags/<run>` and deletes the `last_tagged_uri` of each type, restricted to fixed `/v2/<type>/<id>` paths.
  - Sweeps volumes and keys by name and checks each delete with a GET.
  - Any remaining resource makes the sweep dirty.
- **Marked deleted** only after `CLEAN_CHECKS=3` clean sweeps at least 30 s apart. For an ambiguous create (an intent recorded without an ID), it also needs **1,800 s of uninterrupted clean sweeps**. Any dirty sweep or exception resets the count.
- **Tag** deletion happens on the last check, and the tag's absence is verified too.
- **Tests:** a create hidden for 20 min and then renamed is caught by its tag. 429s and an accepted delete that doesn't take are retried.
- **Residual (low):** after `deleted` there is no extra sweep. The 30-min ambiguous grace makes that acceptable.

### Item 3: budget ledger
- **Retries:** each attempt is a new run directory, with a new reservation keyed by its unique name. A repeated name is refused. `launch` accepts only `prepared`, so a failed run cannot be relaunched.
- **Restarts and a lost `state.json`:**
  - The reservation persists at the full $50 until settlement.
  - A lost `state.json` makes the watchdog fail every tick, and the box self-deletes 30 min after the last pulse.
  - The $50 then stays charged, which is conservative.
- **Per-attempt cost bound:**
  - The PC stops at 0.9 × cap, which is $45.
  - The box deadline is `min(deadline_hours, 0.9 × cap / rate)`, so 13.5 h ≈ $35, checked every minute.
  - Settlement charges `max(rate × verified time, provider delta)`.
- **Not closed:**
  - A missing `ledger.json` reads as `{}`, meaning $0 spent (N1).
  - The stage is inferred from `stop_after`, so `stop_after ≥ 151` is charged only to the $350 project cap (N3).
- **GPU-idle rule:** `gpu < 5`, and not loading, and `idle_since ≥ 1200 s`, **and** `log_age ≥ 1800 s` (controller.py:601-606).
  - `loading` is true until the current process logs a finite step, so the cache step, parity runs and model reloads are exempt.
  - `log_age` is the newest mtime across `out/*.log`. When there is no log, it is `None`, which never counts as idle.
  - This matches "idle GPU AND 30 min without log lines". Tested in `test_gpu_idle` and `test_host_telemetry_uses_first_ten_and_exempts_load`.

### Item 4: tokens
- **The only secret in user-data is the kill token.** The payload is three source files, two unit files, the kill token and two timestamps. The control token is never sent to the box. The old SSH kill-token path is removed from `remote.sh`.
- **Scope:** per the [droplet:delete scope page](https://docs.digitalocean.com/reference/api/scopes/droplet/delete/), `droplet:delete` ("Delete Droplets") requires `droplet:read`, `regions:read`, `sizes:read`, `actions:read`, `image:read` and `snapshot:read`.
  - So it is **delete plus read-only scopes**: no create, power or update.
  - It covers the **whole team**. RUNBOOK says so and recommends a dedicated team.
  - The page doesn't say whether "delete by tag" falls under it. Even if it does, that is still delete-only.
- **API exposure:** user-data is not returned by the Droplet GET or list schema ([Droplets API](https://docs.digitalocean.com/reference/api/reference/droplets/)). It is readable inside the box at `169.254.169.254/metadata/v1/user-data` with no authentication ([metadata](https://docs.digitalocean.com/products/droplets/how-to/access-metadata/)), and cloud-init caches it under `/var/lib/cloud`. See N6.
- **argv, logs and git:**
  - argv carries only file paths (`--control-file`, `--kill-file`, `ExecStart`). `host.py boot` gets timestamps and paths.
  - Error text is redacted, and API errors carry no bodies.
  - `runs/` sits under `/plan/`, which is git-ignored, but only through the local `.git/info/exclude`.
  - The test tokens are fakes.

### Item 5: trainer `--stop-after`
- **What the code does** (cli.py diff):
  - `islice(batches, start, stop)`.
  - The LR multiplier still uses `args.steps`.
  - Numbered checkpoints are written only when `step < stop`.
  - The final checkpoint is saved with `step=stop`.
  - It validates `1 ≤ stop ≤ steps` and `stop > start`.
- **The test checks:**
  - Steps 1-3 of 8 run.
  - The LR at stop equals the 8-step schedule, not the 3-step one.
  - `-step-1` and `-step-2` exist and `-step-3` does not; the final checkpoint has `step==3`.
  - The resumed step-4 log row is **identical** to the uninterrupted run's step-4 row.
  - `stop ≤ resumed step` is rejected.
- **On the 1,200 schedule** with `checkpoint-every 25`:
  - Numbered checkpoints are written at 25-125.
  - The final checkpoint is `hy4.pt`, which `remote.sh` renames to `hy4-step-150.pt`.
  - The LR multiplier at step 150 is **0.9719** (versus 0.1001 for a 150-step horizon), computed with the shipped config.
- **Verdict:** clean and resumable. **The PM still has to rule** whether the pilot is a non-annealed prefix of the 1,200-step run (FIXES changed the runbook to that). Read the pilot's eval with that in mind.

---

## New findings (ranked)

### N1. MEDIUM: the budget ledger fails open, and lives in a folder the PM may move
- **Where:**
  - `budget.py:33`: `rows = json.loads(...) if self.path.exists() else {}`.
  - `controller.py:27`: `RUNS` is hard-coded to `plan/hy4-loop-build/out/cloudops/runs`.
- **Failure:** if `ledger.json` is deleted, if the plan folder is archived or moved (the PM skill archives completed plans), or if `RUNS` is recreated, the next `prepare` and `launch` see $0 spent. After three settled pilots at about $35 each, a fourth is admitted. The month-to-date figure is used only as a per-run delta, so it gives no protection across runs.
- **Fix:**
  - When `ledger.json` is absent but any `runs/*/lease.json` exists, refuse to proceed, or rebuild the ledger from those runs, charging the cap for each unsettled run.
  - Also, at `launch`, refuse if the provider's `month_to_date_usage` already exceeds the remaining stage budget.
  - Move `RUNS` out of the plan folder, or pin it in config.

### N2. LOW: export lock race can mark a completed run `training-failed`
- **Where:** `remote.sh:106` together with `:117-118` (`flock -w 5` under `set -e`).
- **Failure:**
  1. The 30-min scheduled sync runs `export` (120 s SSH timeout; the remote side keeps going after a timeout), which exports the newest numbered checkpoint.
  2. If `train-job` finishes while that export holds the lock, `train-job`'s own `export` gives up after 5 s and exits 1.
  3. `train.exit=1`, so the watchdog stops with `training-failed` and skips the `adapter-150` delivery check.
  4. If the final sync's 35 s export also misses, the run ends without `adapter-150`, and in the worst case without `hy4-step-150.pt.sha256`, so the PC deletes its copy of the step-150 checkpoint.
- **Likelihood:** a few percent per run. There is no money impact.
- **Fix:** in `train-job` use `flock` with no timeout (or `-w 600`). Alternatively, have the scheduled sync skip `export` while `train.started` is present and `train.exit` is not.

### N3. LOW: the stage comes from `stop_after`, so a 151-step config escapes the $100 pilot cap
- **Where:** `controller.py:85-87`.
- **Detail:** a "full" run needs no owner-approval marker, and is checked only against $350. This is policy rather than a bug, but it is the only config-level way around the pilot cap.
- **Fix:** require an explicit approval field, or a PM-held flag file, for `budget_stage: full`.

### N4. LOW: the cloud tests fail under pytest in a fresh tree
- **Where:** `test_lifecycle.py:137` uses `TemporaryDirectory(dir=HERE.parent/".cache")`, but the `mkdir` exists only in `__main__` (:530) and in `test_remote.py`, which runs afterwards.
- **Effect:** `pytest cloud/tests` fails 22 of 23 on a fresh tree, and passes only on a second run or under `python tests/test_lifecycle.py`.
- **Fix:** add `mkdir(exist_ok=True)` in `setUp`.

### N5. LOW: the persistent watchdog unit points into the worktree and the plan folder
- **Where:** RUNBOOK:63-67 runs `.worktrees/cloudops/cloud/controller.py`, and the unit's `ExecStart` and `ConditionPathExists` use that path and `runs/`.
- **Failure:** if the worktree is removed after merge, or the plan is archived, while a run is live, the unit fails on every restart and the PC guard is lost. The box lease still bounds the cost at about 30 min.
- **Fix:** run from the main checkout, and keep `runs/` outside the plan folder (see N1).

### N6. LOW: the kill token is readable by any process on the box, which includes networked containers
- **Detail:**
  - The metadata `user-data` endpoint is unauthenticated, and the copy cached under `/var/lib/cloud` persists on disk.
  - The provision `inside` calls (pip install, `hf download`) run with the default Docker network, so they can reach the endpoint. Training runs with `--network none`.
  - The token can delete any Droplet in the team.
- **Already accepted** (RUNBOOK, FIXES).
- **Mitigation:**
  - Use a dedicated team, as RUNBOOK says.
  - Optionally block `169.254.169.254` from the Docker bridge after boot: `iptables -I DOCKER-USER -d 169.254.169.254 -j DROP`.

### N7. LOW: the launch gate accepts any recent watchdog tick, not the persistent, inhibited unit
- **Where:** `controller.py:272`. A one-shot `controller.py <id> watchdog` satisfies `watchdog_seen`.
- **Risk:** without the installed unit, nothing survives a reboot or inhibits sleep. The box lease still bounds cost.
- **Fix:** at `launch`, check `systemctl --user is-enabled` and `is-active` for `hy4-watch-<id>.service`.

---

## Can money be left running? Updated table

| Path | 37f2c77 | 7c713e1 |
|---|---|---|
| PC crash, reboot, sleep or network loss **before** arming | Unbounded | Bounded. The boot lease deletes the box 30 min after `started`, and the PC re-attaches after a reboot |
| Ambiguous create, listed late | Unbounded | Bounded. Swept by tag and name for 30 min |
| Box wedged **and** PC down | Unbounded | Bounded by the boot lease, if cloud-init ran |
| Guest never runs the boothook **and** PC down | Unbounded | **Still unbounded.** It needs both failures, and the first rental confirms the boothook |
| Kill token revoked or expired **and** PC down | n/a | **Unbounded.** Keep the token's expiry past deadline plus verification |
| Repeated attempts | Unbounded total | Capped at $100 for the pilot and $350 for the project, **unless `ledger.json` is lost** (N1) |
