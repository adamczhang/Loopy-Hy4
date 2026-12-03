# Review: `cloudops` commit 37f2c77 (DigitalOcean MI300X pilot controller)

Reviewer `review-cloudops`, 2026-12-02. This was a desk review of `git show 37f2c77` (`cloud/`, 11 files). The tests ran from
an extracted copy in `out/review-cloudops/src/`. No cloud calls were made, no accounts were touched, and the worktree was not edited.

**Tests:** `cloud/tests/test_lifecycle.py` passes **14 of 14 in 7.8 s** on CPU. Outside a git checkout, 9 tests error and 1 fails,
because `provision` runs `git rev-parse HEAD` (controller.py:291). They pass once a read-only `GIT_DIR` is supplied (see L7).

**DigitalOcean docs check:** all confirmed.
- Size `gpu-mi300x1-192gb` is $2.59/h and is offered only in ATL1
  ([features](https://docs.digitalocean.com/products/droplets/details/features/), [pricing](https://docs.digitalocean.com/products/droplets/details/pricing/)).
- Image `gpu-amd-base` is the AMD AI/ML Ready image, Ubuntu 24.04 ([images](https://docs.digitalocean.com/products/droplets/details/images/)).
- The scratch disk is pre-formatted ext4 with `LABEL=DOSCRATCH`, is **not** auto-mounted, and is 5 TiB
  ([scratch](https://docs.digitalocean.com/products/droplets/how-to/gpu/use-scratch-disk/)). remote.sh:43-46 mounts it by label, which is correct.
- Billing: "GPU Droplets are billed per second with a minimum charge of 60 seconds or $0.01", and "you are still billed for GPU
  Droplets that are powered off" ([pricing](https://docs.digitalocean.com/products/droplets/details/pricing/)). The `max(60, elapsed)` rule in
  controller.py:419 matches. Recommendation.md's "5-minute minimum" is out of date.
- Scopes: `droplet:delete` requires `droplet:read`, `regions:read`, `sizes:read`, `actions:read`, `image:read` and `snapshot:read`
  ([scope](https://docs.digitalocean.com/reference/api/scopes/droplet/delete/)). That matches RUNBOOK step 2.
- Endpoints: `/v2/sizes`, `/v2/images/{slug}`, `/v2/account/keys`, `/v2/droplets`, `/v2/volumes`, `DELETE` → 204 and the metadata
  `/metadata/v1/id` all match the [API reference](https://docs.digitalocean.com/reference/api/reference/). The balance endpoint
  `GET /v2/customers/my/balance` exists but is not used (see M2).

**What holds up well:**
- Tokens never appear in argv, in a subprocess environment, in logs or in user-data.
- The kill token goes over SSH stdin into a 0600 file on root-only tmpfs.
- The metadata ID is checked before arming.
- Errors carry no response bodies.
- The run name has a random suffix and cleanup is reconciled by name.
- Teardown always deletes. It never powers off.
- The final copy is bounded (about 150 s), and a failed copy cannot block deletion.
- Retries never replay a create.
- Once the host lease is armed, the worst case is bounded at **deadline + about 1 min (13.5 h ≈ $35)**. That bound fails only if the PC
  watchdog is down at the same time as the host is wedged or rebooted.

---

## HIGH: paths that can leave a billable Droplet running with no time limit

### H1. Nothing protects the period before the host lease is armed if the PC dies, sleeps, reboots or goes offline
`controller.py:224-265`, RUNBOOK "PM agent commands" (`systemd-run --user ... watchdog --loop`), DESIGN "bootstrap interval … covered by the PC watchdog".

- **Failure scenario:** the Droplet is created at controller.py:229. The host lease is armed only at :265, after the Droplet is
  `active`, SSH answers and files are copied. That typically takes 5-15 min, and up to the 15-min bootstrap timeout plus the poll loop
  (:236, up to 60 × about 25 s). During that window the PC watchdog is the only guard, and it does not survive much:
  - `systemd-run --user` makes a **transient** unit, which is gone after a reboot. Lingering keeps the user manager alive but does not
    recreate transient units.
  - The control token sits in `/run/user/1000` (tmpfs) and is gone after a reboot too.
  - Nothing inhibits sleep.

  So a PC crash, reboot, suspend or network loss in that window leaves an unarmed MI300X billing **$62/day until a human notices**.
  After arming, the same events are covered: the host lease deletes the Droplet 30 min after the last pulse.
- **Fix (any of these; the first two are cheap):**
  - (a) Install a persistent, enabled user unit (`~/.config/systemd/user/hy4-watch@.service`, `Restart=always`, `WantedBy=default.target`).
    Keep the control token in a persistent 0600 file, or use `systemd-creds encrypt`, so the watchdog re-attaches after a reboot. The
    current RUNBOOK recovery step is manual.
  - (b) Wrap the watchdog in `systemd-inhibit --what=sleep:idle:handle-lid-switch`.
  - (c) Arm a pre-SSH lease at boot through cloud-init `user_data`: the kill token, the absolute deadline and a short lease, for example
    45 min unless the PC renews the pulse. The cost is that the delete-only token is stored in DigitalOcean's Droplet metadata. The
    recommendation deliberately avoided that, so it is the owner's call. It is the only option that also covers a dead PC.

### H2. Reconciling an ambiguous create gives up after 180 s, and then the watchdog exits for good
`controller.py:393-400` (`RECONCILE_SECONDS = 180`, :29), `:521-522` (`supervise` returns on `phase=deleted`), `transport.py:58` (12-s timeout on POST).

- **Failure scenario:** `POST /v2/droplets` times out at 12 s or returns a 5xx after DigitalOcean has accepted it. `droplet_id` is never
  recorded. Teardown lists Droplets by name for 180 s, and if the new Droplet is not yet listed (eventual consistency, a slow API, or
  the list call failing), it writes `phase=deleted` and the watchdog service ends. When the Droplet appears later, it has no SSH key
  registered (that was deleted), no lease and no watcher. **Cost is unbounded.** The test (`test_ambiguous_create_is_reconciled`) only
  covers the case where the Droplet is listed at once.
- **Fix:**
  - Raise the create timeout to 60 s.
  - Add `"tags": ["hy4-pilot", <run name>]` to the create call, and sweep by both name and tag.
  - When `droplet_id` is missing, don't declare the run deleted until sweeps have come back clean for at least 15 min, over at least 3
    consecutive sweeps.
  - Keep the watchdog doing a final sweep about 30 min after `deleted` before it exits.
  - Add a test where the fake Ocean hides the Droplet from listings for N seconds.

---

## MEDIUM

### M1. The GPU-idle stop fires on model loads and CPU-bound cache work
`controller.py:452-457`, `remote.sh:71-87`.

- `gpu.phase` is touched (remote.sh:71) **before** `trainer cache`. After that, parity, warm-up training and detached training each
  reload the model in a fresh container. The trainer runbook budgets 5-15 min per load (RUNBOOK-MI300X:172) and 15-45 min for the cache,
  which is "dependent on scratch random reads" (:179).
- The rule is GPU below 5% across 5 consecutive 5-min samples (≥ 1200 s), with **no** log-activity condition. Two back-to-back loads, or
  a CPU-bound part of the cache step, can kill a healthy run and waste an attempt ($3-6 plus diagnosis).
- recommendation.md specifies GPU below 5% **and** no new log line for 30 min.
- **Fix:** implement that AND. Check the latest mtime among `out/*.log` in `host.py status`. Alternatively, apply the idle rule only after
  the first detached training step.

### M2. The cap is per attempt only; nothing tracks spend across attempts or checks the provider balance
`controller.py:416-422`, `config.example.json:7-8`.

- The trainer runbook says the "$100 limit includes compute, storage and transfer across all attempts" (RUNBOOK-MI300X:5-6).
- Each run has its own $50 cap and a 13.5-h deadline (about $35). Three failed attempts and a retry can therefore exceed $100, and
  nothing stops it.
- recommendation.md specified spend as the larger of rate × time and DigitalOcean's own figure (`/v2/customers/my/balance`, scope
  `billing:read`), plus a final balance read. Neither is implemented, and `billing:read` is not in the RUNBOOK scopes.
- The cap figure itself is inconsistent: brief-common says $100, recommendation.md says $40 (trigger at $36), and the config says $50
  with a $45 trigger.
- **Fix:**
  - Add a `runs/ledger.json`. At teardown, record the verified (created → deleted) time × rate.
  - In `prepare`, refuse to proceed unless the remaining budget covers the attempt, and set `deadline_hours = (remaining − reserve) / rate`.
  - Optionally read `month_to_date_usage` at launch and at teardown and log the change.

### M3. The final export has 35 s, so a completed run usually ends without `adapter-150`
`controller.py:319`, `remote.sh:130`.

- On `completed`, the final sync calls `export` with a 35-s SSH timeout.
- `trainer export` starts a new ROCm container, imports torch and transformers, then loads the checkpoint. That plausibly takes more than
  35 s.
- If it does: `adapter-150` is missing, `final_sync_ok=false` and the Droplet is deleted. The RUNBOOK's success criterion
  (`final_sync_ok=true`) then fails on a good run.
- `hy4-step-150.pt` is probably copied, so the adapter can still be exported locally, but that is a manual step.
- **Fix:** run the export inside `train-job` (remote.sh:105), after the `mv` and before the EXIT trap writes `train.exit`. Then
  "completed" implies the adapter already exists, and the final sync only copies.

### M4. Checkpoint checksums are not end-to-end, so a truncated copy can be accepted for resume
`controller.py:324-327`, `:174-175`, trainer `artifacts.py:46` (`torch.save` writes straight to its final name).

- The `.pt.sha256` file is computed **locally from whatever rsync pulled**.
- A 30-min sync, or the final sync (where `systemctl stop` doesn't stop the container; see M5), can copy `hy4-step-N.pt` while
  `torch.save` is still writing it. The truncated file then gets a matching local checksum, and `prepare` accepts it as a resume checkpoint.
- **Fix:**
  - Make the trainer save to a temporary file and rename it.
  - Have the host write `hy4-step-N.pt.sha256` once the checkpoint is complete, for example in `export` or in `train-job`.
  - Verify the copy locally against the host's sum.
  - Exclude `hy4.pt` while training runs.

### M5. `systemctl stop hy4-train.service` does not stop the trainer
`remote.sh:92-93` with `inside` at :17-23, and `controller.py:315`.

- The unit runs the `docker run --rm` client. The container itself runs under containerd, outside the unit's cgroup.
- Stopping the unit kills the client and leaves the container running. The final sync's "stop training" therefore does nothing, which
  feeds M4. It also makes `status` report `train_exit` from the trap while the GPU is still training.
- **Fix:** start the container with `--name hy4-train`, and add `ExecStop=docker stop -t 20 hy4-train` (or call it directly in the
  stop path).

### M6. The throughput stop uses a rolling window instead of the first ten steps
`host.py:86, 98-99`, `controller.py:449-451`.

- The trainer runbook (RUNBOOK-MI300X:203-205) and DESIGN specify the first ten steps of each process.
- `window_tok_s` is computed from the **last** 10 rows at every tick, so a slow stretch later in the run kills a healthy run: long
  documents, page-cache misses on Engram rows, or checkpoint I/O.
- **Fix:** compute the window over `rows[:10]` of the current process log, and only once at least 10 rows exist.

### M7. The tokens' delete permissions are never tested before money is spent
`controller.py:219-222`.

- Before the create call, only `GET` is tried with each token.
- A kill token mis-scoped to read-only makes the host lease fail on every tick, silently (host.py:49 swallows the error and the timer
  retries).
- A control token without `droplet:delete`, `ssh_key:delete` or `block_storage:delete` makes teardown fail. The host lease then deletes
  the Droplet 30 min later, but the key and volume are left behind.
- **Fix:** probe each delete permission against a resource that cannot exist, for example `DELETE /v2/droplets/1`,
  `/v2/account/keys/1` and `/v2/volumes/<random-uuid>`. Expect 404 and abort on 403.
- The docs don't say whether a missing scope is checked before the resource lookup. Confirm that once during owner setup with a
  read-only token.

### M8. `trainer-stop-after.patch` quietly changes the training recipe and is applied without tests
`cloud/trainer-stop-after.patch`, `remote.sh:31`, `controller.py:166, 281`.

- The pilot runs `--steps 1200 --stop-after 150`. With `warmup_steps=15` and `min_lr_ratio=0.1` (optimizer.py:15-16, :53-59), the
  learning-rate multiplier at step 150 is **0.97**: the pilot ends close to peak LR and never anneals.
- The trainer runbook's pilot is `--steps 150` (RUNBOOK-MI300X:196), which fully decays.
- That makes the pilot a resumable prefix of the full 1,200-step run (REPORT D8, deferred), which is a reasonable choice. But it is a
  training decision, and it was made in ops code. It also changes how the pilot's eval should be read: an unannealed adapter will look
  worse than its recipe deserves.
- The patch is applied only to the copy on the host (`patch -p1` at :281). No test in `trainer/tests` covers `--stop-after`, so the
  first time the patched loop runs is on the rented GPU.
- The extra peak-memory print is harmless.
- **Fix:** land `--stop-after` as a real trainer change on the trainer branch, with unit tests for the stop step, the checkpoint names
  and the LR at the stop step, and delete the patch. Have the PM rule on whether the pilot horizon is 150 or 1200.

### M9. The fake-cloud tests skip most of the failure paths they are meant to cover
`cloud/tests/fake_node.py:73-116`, `test_lifecycle.py`.

- `fake_node.remote()` replaces `remote.sh` entirely. Not exercised:
  - all of `remote.sh`: mount, provision, preflight, the `train-job` trap, export;
  - `host.py arm`: the metadata check and the token read-back;
  - `host.py status`: the window, the GPU sensor, `train.exit` and the `is-failed` check;
  - the systemd timer and service.
- The telemetry is injected as finished JSON, so the controller's rules are tested but host-side measurement is not.
- Untested failure paths:
  - `bootstrap-timeout`;
  - launch refusing to start without a watchdog, the price-quote check and the image-region check;
  - 429 or 5xx errors during teardown, and a DELETE that doesn't take (the `return False` retry path);
  - a delayed listing after an ambiguous create (H2);
  - a crash between the POST and the state write;
  - sync-lock contention during the final sync (it works by accident: `BlockingIOError` is an `OSError`);
  - the `supervise` loop and restart;
  - clock skew.
- The fake API is perfectly consistent: deletes take effect at once and there is no pagination.
- `remote.sh` has no shell test at all.
- **Fix:**
  - Run the real `remote.sh` and `host.py` against a temporary root, with `docker`, `systemctl` and `systemd-run` stubbed on `PATH`.
  - Add fault injection to `Ocean`: delayed list visibility, a 429 on N calls, a DELETE that is accepted but the resource still present.
  - Add `bootstrap-timeout` and quote-refusal tests.

### M10. The no-new-step window after detached start leaves little margin
`controller.py:461-463`.

- `train_since` starts the 30-min clock. The detached trainer then reloads layers 11-41, the head and the cache handle (5-15 min by the
  runbook) before its first step, so a slow-disk host loses the attempt.
- **Fix:** use 45 min for the first step after `train_since`, or key the rule on log mtime as in M1.

---

## LOW

- **L1. Clock skew.** Spend and the deadline use DigitalOcean's `created_at` against the PC clock (controller.py:234, 416-419). A PC
  clock that runs slow under-counts spend by the same amount. **Fix:** estimate the offset from the API's `Date` header and take the
  larger of the two.
- **L2. The token boundary is the Unix user.**
  - The 0600 token file in `/run/user/1000` can be read by every process of the user, which includes every agent. "Subagents get only the
    path" is a convention, not something the OS enforces.
  - The controller does not set `prctl(PR_SET_DUMPABLE, 0)` or `RLIMIT_CORE=0`, so a core dump (systemd-coredump) would contain the
    token.
  - **Fix:** set both. Optionally run the controller as a separate user.
- **L3. Trust on first use of the host key.** `StrictHostKeyChecking=accept-new` (transport.py:105). A man-in-the-middle on the first
  connection would receive the delete-only kill token and could feed false telemetry. The risk is low. A fix would mean injecting host
  keys through cloud-init, which has the same metadata trade-off as H1(c).
- **L4. A host reboot erases the host lease.** The units are in `/run/systemd/system` and the token is on tmpfs. The PC's 30-min
  unreachable rule covers this, and it is documented. It only matters together with H1.
- **L5. The hourly heartbeat stays in `watchdog.log`** (controller.py:468-474). recommendation.md wants an hourly heartbeat to the PM
  with balance, ETA and drive temperatures. The PM agent has to tail the log. Document that.
- **L6. Host supply chain.** `pytest>=8` is unpinned (remote.sh:63). The container runs as root with `seccomp=unconfined` and
  `SYS_PTRACE`. `/run` is not mounted into it, so the kill token stays out of reach. Pin pytest.
- **L7. The tests need a git HEAD.** `provision` calls `git rev-parse HEAD` (controller.py:291), so the suite fails in an extracted tree.
  **Fix:** if `.git` is missing, fall back to a digest of `inputs.json` or a recorded revision.
- **L8. The watchdog crash path.** A non-dict `status` reply raises `AttributeError`, which `supervise` doesn't catch (controller.py:523).
  The process then crash-loops under `Restart=on-failure`. Each tick still refreshes the host pulse, so only the deadline limits cost
  (about $35). **Fix:** catch `Exception` in `supervise` and validate the shape of the telemetry.
- **L9. Possible Hugging Face gating.** If `tencent/Hy4-flash-FP8` is gated, `hf download` fails without a token (remote.sh:65). That
  costs about one setup hour and no more. Confirm the repo is public before renting.

---

## Can money be left running? Summary

| Path | Bounded? |
|---|---|
| Controller crashes or is killed, PC alive | Yes. The watchdog tears down, or the host lease fires after arming |
| PC crash, reboot, sleep or network loss **before** the lease is armed (about 5-25 min window) | **No (H1)** |
| PC crash, reboot, sleep or network loss **after** arming | Yes, ≤ 30 min after the last pulse |
| Ambiguous create, Droplet listed late (> 180 s) | **No (H2)** |
| API errors or rate limits during teardown | Yes. Retries every 30 s, and the host lease fires 30 min after the pulse stops |
| Teardown copy hangs | Yes. Bounded at about 150 s, and deletion proceeds |
| Box wedged, PC alive | Yes. Unreachable after 30 min, then deleted through the API |
| Box wedged **and** PC down | **No.** This is inherent; only H1(c) plus a provider-side cap would help |
| Volumes, snapshots, reserved IPs | None are created. Volumes and keys are swept by name; snapshots and IPs are not swept (nothing creates them) |
| Repeated attempts | Each one is capped; the total is **not** (M2) |
