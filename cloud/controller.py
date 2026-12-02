#!/usr/bin/env python3
"""Run one Hy4 training attempt with a PC-owned DigitalOcean lease."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from transport import API, Failed, SSH, TOKEN_NAMES, command, read_token

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LAB = Path("/run/media/adam-zhang/LAB")
RUNS = LAB / "Projects/hy4-loop-adapter/plan/hy4-loop-build/out/cloudops/runs"
REMOTE = "/scratch/loop-pilot"
HOST = "/run/hy4-cloud"
TRAINER_CONFIG = "trainer/configs/hy4-flash-fp8-mi300x.json"
PERIOD = 300
RECONCILE_SECONDS = 180
REDACT = re.compile(r"(?i)(?:(?:dop|doo|dor)_v[0-9]+_|rpa_)[a-z0-9_-]+")


def timestamp(when):
    return datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="seconds")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_mount():
    command(["findmnt", "--mountpoint", str(LAB), "--noheadings"], timeout=5)


def config(path):
    cfg = json.loads(path.read_text())
    expected = json.loads((HERE / "config.example.json").read_text())
    if cfg.keys() != expected.keys():
        raise Failed("Run config keys must match config.example.json")
    for field in ("region", "size", "image"):
        if not re.fullmatch(r"[a-z0-9-]{1,64}", cfg[field]):
            raise Failed(f"Invalid {field}")
    for field in ("hourly_rate", "volume_hourly_rate", "cap", "deadline_hours"):
        number = cfg[field]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise Failed(f"Invalid {field}")
    if not all(cfg[field] > 0 for field in ("hourly_rate", "cap", "deadline_hours")):
        raise Failed("Hourly rate, cap and deadline must be positive")
    if type(cfg["scratch_min_bytes"]) is not int or cfg["scratch_min_bytes"] < 600_000_000_000:
        raise Failed("At least 600 GB of free scratch is required")
    if type(cfg["stop_after"]) is not int or not 11 <= cfg["stop_after"] <= 1200:
        raise Failed("Stop step must be between 11 and 1200")
    if bool(cfg["resume_run"]) != bool(cfg["resume_checkpoint"]):
        raise Failed("Specify both resume paths or neither")
    for field in ("shards", "tokenizer_dir", "resume_run", "resume_checkpoint"):
        if cfg[field] is not None:
            cfg[field] = str(Path(cfg[field]).expanduser().resolve())
    return cfg


def inputs(shards, tokenizer):
    manifest_path = shards / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train_tokens = 0
    hashes = {"data/manifest.json": digest(manifest_path)}
    for shard in manifest["shards"]:
        name = shard["path"]
        if Path(name).name != name or name in ("", ".", ".."):
            raise Failed("Shard paths must be plain file names")
        path = shards / name
        if path.is_symlink() or not path.is_file():
            raise Failed("Shard path must reference a regular local file")
        hashes["data/" + name] = digest(path)
        if shard["split"] == "train":
            train_tokens += shard["active_tokens"]
    if not 0 < train_tokens <= 5_200_000:
        raise Failed("Pilot lineage requires 1–5,200,000 active train tokens")
    tokenizer_files = manifest["tokenizer"]
    if not tokenizer_files:
        raise Failed("Manifest must specify the tokenizer hashes")
    for name, expected in tokenizer_files.items():
        path = tokenizer / name
        if Path(name).name != name or not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise Failed("The tokenizer files must match the data manifest")
        hashes["tokenizer/" + name] = expected
    for path in sorted((REPO / "trainer").rglob("*")):
        relative = path.relative_to(REPO)
        if path.is_file() and not path.is_symlink() and not any(
            part.startswith(".") or part.endswith(".egg-info") or part == "__pycache__"
            for part in relative.parts
        ):
            hashes[str(relative)] = digest(path)
    hashes["trainer-stop-after.patch"] = digest(HERE / "trainer-stop-after.patch")
    return hashes


class Run:
    def __init__(self, root, api=None, ssh=None, clock=time.time):
        self.root = root
        self.api = api
        self.ssh_factory = ssh or (lambda ip: SSH(root, ip))
        self.clock = clock
        self.state_path = root / "state.json"
        self.cfg = json.loads((root / "config.json").read_text())
        self.name = json.loads((root / "lease.json").read_text())["name"]

    @contextmanager
    def lock(self, name, nonblocking=False):
        with (self.root / f"{name}.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
            yield

    def state(self):
        return json.loads(self.state_path.read_text())

    def change(self, **updates):
        with self.lock("state"):
            state = self.state()
            state.update(updates)
            self.write_json(self.state_path, state)

    @staticmethod
    def write_json(path, value):
        temporary = path.with_name(f".{path.name}.{os.getpid()}")
        with temporary.open("w") as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def log(self, message):
        with (self.root / "watchdog.log").open("a") as stream:
            stream.write(timestamp(self.clock()) + " " + REDACT.sub("[redacted]", message) + "\n")

    @classmethod
    def prepare(cls, root, cfg):
        shard_path = Path(cfg["shards"])
        tokenizer = Path(cfg["tokenizer_dir"])
        hashes = inputs(shard_path, tokenizer)
        trainer_config = json.loads((REPO / TRAINER_CONFIG).read_text())
        sys.path.insert(0, str(REPO / "trainer/src"))
        try:
            from loop_trainer.data import TrainingData

            TrainingData.open(shard_path, tokenizer_dir=tokenizer, seq_len=trainer_config["seq_len"],
                              stop_ids=trainer_config["loss"]["stop_ids"],
                              marker_ids=trainer_config["think_token_ids"])
        finally:
            sys.path.pop(0)
        command(["git", "-C", str(REPO), "apply", "--check", str(HERE / "trainer-stop-after.patch")])
        if cfg["resume_run"]:
            previous = Path(cfg["resume_run"])
            checkpoint = Path(cfg["resume_checkpoint"])
            if checkpoint.parent != previous / "artifacts" or not checkpoint.is_file():
                raise Failed("Resume checkpoint must be an artifact of the indicated prior run")
            if hashes != json.loads((previous / "inputs.json").read_text()):
                raise Failed("Resume requires identical trainer, config, tokenizer and shard bytes")
            if digest(checkpoint) != checkpoint.with_suffix(".pt.sha256").read_text().strip():
                raise Failed("Resume checkpoint failed its copy-back checksum")
        root.mkdir(parents=True, mode=0o700)
        cls.write_json(root / "config.json", cfg)
        cls.write_json(root / "lease.json", {"name": "hy4-" + root.name + "-" + os.urandom(5).hex()})
        cls.write_json(root / "inputs.json", hashes)
        trainer_config["tokenizer_path"] = f"{REMOTE}/data/tokenizer"
        cls.write_json(root / "training-config.json", trainer_config)
        cls.write_json(root / "state.json", {"phase": "prepared"})
        command(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "hy4-run",
                 "-f", str(root / "identity")])
        (root / "identity").chmod(0o600)

    def names(self, path, key):
        return [item for item in self.api.list(path, key) if item["name"] == self.name]

    def ssh(self, state=None):
        state = self.state() if state is None else state
        return self.ssh_factory(str(ipaddress.IPv4Address(state["ip"])))

    def remote(self, action, *args, timeout=25, data=None):
        return self.ssh().call("bash", f"{HOST}/remote.sh", action, *args, timeout=timeout, data=data)

    def phase(self, expected, next_phase, **updates):
        with self.lock("state"):
            state = self.state()
            if state["phase"] not in expected or state.get("stop"):
                raise Failed(f"Cannot enter {next_phase} from current phase")
            self.write_json(self.state_path, dict(state, phase=next_phase, **updates))

    def launch(self, kill_token):
        # Hold this lock only during create. Watchdog can inspect state while SSH is booting.
        with self.lock("create"):
            state = self.state()
            if self.clock() - state.get("watchdog_seen", 0) > PERIOD + 30:
                raise Failed("Start the independent PC watchdog before launch")
            plan = next((item for item in self.api.list("/v2/sizes", "sizes")
                         if item["slug"] == self.cfg["size"]), None)
            if not plan or not plan["available"] or self.cfg["region"] not in plan["regions"]:
                raise Failed("Configured GPU plan is not available in this region")
            if Decimal(str(plan["price_hourly"])) > Decimal(str(self.cfg["hourly_rate"])):
                raise Failed("Provider quote exceeds the configured Droplet rate")
            image = self.api.request("GET", f"/v2/images/{self.cfg['image']}")["image"]
            if self.cfg["region"] not in image["regions"]:
                raise Failed("Configured base image is not available in this region")
            # Test the read scopes needed for verification before creating anything.
            self.api.request("GET", "/v2/volumes?per_page=1")
            self.api.request("GET", "/v2/account/keys?per_page=1")
            API(kill_token, self.api.base).request("GET", "/v2/droplets?per_page=1")
            self.phase({"prepared"}, "launching", intent=self.clock())
            key = self.api.request("POST", "/v2/account/keys", {
                "name": self.name, "public_key": (self.root / "identity.pub").read_text().strip(),
            })["ssh_key"]
            self.change(key_id=key["id"])
            self.change(droplet_intent=self.clock())
            droplet = self.api.request("POST", "/v2/droplets", {
                "name": self.name, "region": self.cfg["region"], "size": self.cfg["size"],
                "image": self.cfg["image"], "ssh_keys": [key["id"]],
                "backups": False, "monitoring": False,
            })["droplet"]
            born = datetime.fromisoformat(droplet["created_at"]).timestamp()
            self.change(droplet_id=droplet["id"], born=born)
        for _ in range(60):
            if self.state().get("stop"):
                raise Failed("Watchdog stopped the rental during bootstrap")
            droplet = self.api.request("GET", f"/v2/droplets/{droplet['id']}")["droplet"]
            ip = next((entry["ip_address"] for entry in droplet["networks"]["v4"]
                       if entry["type"] == "public"), None)
            if droplet["status"] == "active" and ip:
                self.change(ip=ip)
                try:
                    ssh = self.ssh()
                    ssh.call("true")
                except Failed:
                    time.sleep(5)
                    continue
                break
            time.sleep(5)
        else:
            raise Failed("Droplet did not become reachable in the bootstrap window")

        deadline = born + self.cfg["deadline_hours"] * 3600
        if ssh.call("findmnt", "-n", "-o", "FSTYPE", "--target", "/run").strip() != b"tmpfs":
            raise Failed("Remote /run must be tmpfs to receive kill token")
        ssh.call("install", "-d", "-m", "0700", HOST)
        for file in ("remote.sh", "host.py", "transport.py", "hy4-deadman.service", "hy4-deadman.timer"):
            directory = "/run/systemd/system" if file.startswith("hy4-deadman.") else HOST
            dest = f"{directory}/{file}"
            ssh.call("sh", "-c", f"umask 077; cat > {dest}; chmod 0700 {dest}"
                     if file == "remote.sh" else f"umask 077; cat > {dest}",
                     data=(HERE / file).read_bytes())
        self.remote("arm", droplet["id"], deadline, data=kill_token)
        self.phase({"launching"}, "launched", armed_at=self.clock())
        self.log(f"launched droplet={droplet['id']} deadline={timestamp(deadline)}")

    def provision(self):
        hashes = json.loads((self.root / "inputs.json").read_text())
        shard_path = Path(self.cfg["shards"])
        if inputs(shard_path, Path(self.cfg["tokenizer_dir"])) != hashes:
            raise Failed("Approved inputs changed after prepare")
        self.phase({"launched"}, "provisioning")
        self.remote("mount", self.cfg["scratch_min_bytes"], timeout=600)
        ssh = self.ssh()
        ssh.call("install", "-d", "-m", "0700", f"{REMOTE}/repo/cloud", f"{REMOTE}/data/tokenizer")
        ssh.copy(str(REPO / "trainer") + "/", f"{REMOTE}/repo/trainer/")
        for name in ("probe.py", "trainer-stop-after.patch"):
            ssh.copy(str(HERE / name), f"{REMOTE}/repo/cloud/{name}")
        ssh.call("sh", "-c", f"cd {REMOTE}/repo && patch -p1 --batch --forward < cloud/trainer-stop-after.patch")
        for path in hashes:
            if path.startswith("data/"):
                ssh.copy(str(shard_path / Path(path).name), f"{REMOTE}/data/shards/", timeout=1200)
            elif path.startswith("tokenizer/"):
                ssh.copy(str(Path(self.cfg["tokenizer_dir"]) / Path(path).name), f"{REMOTE}/data/tokenizer/")
        ssh.copy(str(shard_path / "manifest.json"), f"{REMOTE}/out/dataset-manifest.json")
        ssh.copy(str(self.root / "inputs.json"), f"{REMOTE}/out/inputs.json")
        ssh.copy(str(self.root / "training-config.json"), f"{REMOTE}/repo/{TRAINER_CONFIG}")
        ssh.copy(str(self.root / "training-config.json"), f"{REMOTE}/out/training-config.json")
        revision = command(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip() + b"\n"
        ssh.call("sh", "-c", f"cat > {REMOTE}/out/trainer-revision.txt", data=revision)
        if self.cfg["resume_checkpoint"]:
            ssh.copy(self.cfg["resume_checkpoint"], f"{REMOTE}/resume.pt", timeout=1200)
        self.remote("provision", timeout=7200)
        self.phase({"provisioning"}, "provisioned")

    def preflight(self):
        self.phase({"provisioned"}, "preflight")
        self.remote("preflight", self.cfg["stop_after"], timeout=10800)
        self.phase({"preflight"}, "ready")

    def train(self):
        self.phase({"ready"}, "training", train_since=self.clock())
        self.remote("train", self.cfg["stop_after"])
        self.log("detached trainer started")

    def sync(self, *, final=False):
        ssh = self.ssh()
        files = self.root / "artifacts"
        files.mkdir(exist_ok=True)
        with self.lock("sync", nonblocking=True):
            if final and self.state()["phase"] == "training":
                try:
                    ssh.call("systemctl", "--no-block", "stop", "hy4-train.service", timeout=8)
                except Failed:
                    pass
            try:
                self.remote("export", timeout=35 if final else 120)
            except Failed:
                self.log("adapter export unavailable; attempting checkpoint and log copy")
            ssh.copy(f"{REMOTE}/out/", str(files) + "/", pull=True,
                     timeout=105 if final else 1800)
            for checkpoint in files.glob("hy4-step-*.pt"):
                checksum = checkpoint.with_suffix(".pt.sha256")
                if not checksum.exists() or checksum.stat().st_mtime_ns < checkpoint.stat().st_mtime_ns:
                    checksum.write_text(digest(checkpoint) + "\n")
            for directory in sorted(files.glob("adapter-*")):
                sums = {name: checksum for checksum, name in (
                    line.split() for line in (directory / "SHA256SUMS").read_text().splitlines()
                )}
                for name in ("ckpt_final.safetensors", "ckpt_final.json"):
                    if digest(directory / name) != sums.get(name):
                        raise Failed("Adapter checksum verification failed")
            self.log("sync complete")

    def teardown(self, reason):
        try:
            with self.lock("teardown", nonblocking=True), self.lock("create"):
                return self._teardown(reason)
        except BlockingIOError:
            return False

    def _teardown(self, reason):
        state = self.state()
        if state["phase"] == "deleted":
            return True
        if not state.get("stop"):
            self.change(stop=reason)
            self.log(f"teardown requested reason={reason}")
        if state.get("ip") and not state.get("final_sync_started"):
            self.change(final_sync_started=True)
            try:
                self.sync(final=True)
                if (state.get("stop", reason) == "completed"
                        and not (self.root / "artifacts" / f"adapter-{self.cfg['stop_after']}").is_dir()):
                    raise Failed("Final adapter was not delivered")
                self.change(final_sync_ok=True)
            except (Failed, OSError, ValueError):
                self.change(final_sync_ok=False)
                self.log("final sync incomplete; continuing deletion")
        known_id = state.get("droplet_id")
        if known_id is not None:
            self.api.request("DELETE", f"/v2/droplets/{known_id}", absent=True)
        ids = {item["id"] for item in self.names("/v2/droplets", "droplets")}
        for droplet_id in ids - {known_id}:
            self.api.request("DELETE", f"/v2/droplets/{droplet_id}", absent=True)
        if known_id is not None:
            ids.add(known_id)
        for droplet_id in ids:
            if self.api.request("GET", f"/v2/droplets/{droplet_id}", absent=True) is not None:
                return False
        volumes = set(self.state().get("volume_ids", []))
        volumes.update(resource["id"] for resource in self.names("/v2/volumes", "volumes"))
        if volumes:
            self.change(volume_ids=sorted(volumes))
        for volume in volumes:
            self.api.request("DELETE", f"/v2/volumes/{volume}", absent=True)
            if self.api.request("GET", f"/v2/volumes/{volume}", absent=True) is not None:
                return False
        keys = {item["id"] for item in self.names("/v2/account/keys", "ssh_keys")}
        if state.get("key_id") is not None:
            keys.add(state["key_id"])
        for key_id in keys:
            self.api.request("DELETE", f"/v2/account/keys/{key_id}", absent=True)
            if self.api.request("GET", f"/v2/account/keys/{key_id}", absent=True) is not None:
                return False

        if self.names("/v2/droplets", "droplets") or self.names("/v2/volumes", "volumes"):
            return False
        if self.names("/v2/account/keys", "ssh_keys"):
            return False
        for intent, resource in (("intent", "key_id"), ("droplet_intent", "droplet_id")):
            if intent in state and resource not in state and self.clock() - state[intent] < RECONCILE_SECONDS:
                return False
        for name in ("identity", "identity.pub", "known_hosts", "known_hosts.old"):
            (self.root / name).unlink(missing_ok=True)
        self.change(phase="deleted")
        self.log("API verified Droplet, run volumes and account SSH key absent")
        return True

    def watchdog(self, *, sync_due=None):
        now = self.clock()
        self.change(watchdog_seen=now)
        state = self.state()
        phase = state["phase"]
        if phase == "deleted":
            return True
        if state.get("stop"):
            self.log(f"heartbeat phase={phase} cleanup=pending")
            return self.teardown(state["stop"])
        if "intent" not in state:
            self.log("heartbeat phase=prepared")
            return False

        born = state.get("born", state.get("droplet_intent", state["intent"]))
        elapsed = max(0, now - born)
        rate = sum(Decimal(str(self.cfg[key])) for key in ("hourly_rate", "volume_hourly_rate"))
        spend = Decimal(str(max(60, elapsed))) * rate / 3600
        reason = None
        if spend >= Decimal(str(self.cfg["cap"])) * Decimal("0.9"):
            reason = "spend-cap"
        elif elapsed >= self.cfg["deadline_hours"] * 3600:
            reason = "wall-deadline"

        telemetry = {}
        if not reason and state.get("ip") and phase != "launching":
            try:
                telemetry = json.loads(self.remote("status", timeout=12))
                self.change(last_contact=now)
            except (Failed, ValueError):
                if now - state.get("last_contact", state.get("armed_at", born)) >= 1800:
                    reason = "unreachable"
        elif not reason and phase == "launching" and elapsed >= 900:
            reason = "bootstrap-timeout"

        changes = {}
        step = telemetry.get("step", 0)
        if step > state.get("step", 0):
            changes.update(step=step, last_step_at=now)
        last_step = changes.get("last_step_at", state.get("last_step_at"))
        if not reason and last_step is None and elapsed >= 10800:
            reason = "no-training-within-three-hours"
        if not reason and telemetry.get("train_exit") is not None:
            if telemetry["train_exit"] == "0" and step == self.cfg["stop_after"]:
                reason = "completed"
            else:
                reason = "training-failed"
        window = telemetry.get("window_tok_s")
        if not reason and window is not None and window < 200:
            reason = "low-throughput"
        activity = telemetry.get("gpu")
        idle_since = state.get("idle_since")
        if activity is not None and activity < 5:
            idle_since = now if idle_since is None else idle_since
            if not reason and now - idle_since >= 1200:
                reason = "idle-gpu"
        else:
            idle_since = None
        changes["idle_since"] = idle_since
        progress_since = max(last_step or 0, state.get("train_since", 0))
        if not reason and progress_since and now - progress_since >= 1800:
            reason = "no-new-step"
        log_fields = (f"droplet={state.get('droplet_id', '-')} phase={phase} "
                      f"uptime_min={elapsed / 60:.1f} spend=${spend:.2f}/${self.cfg['cap']:.2f} "
                      f"step={step or state.get('step', 0)} tok_s={telemetry.get('tok_s')} gpu={activity}")
        self.log(f"heartbeat {log_fields} stop={reason or '-'}")
        if now - state.get("last_summary", born) >= 3600:
            speed = telemetry.get("tok_s")
            remaining = max(0, self.cfg["stop_after"] - max(step, state.get("step", 0)))
            eta = timestamp(now + remaining * 32768 / speed) if speed and speed > 0 else "unknown"
            self.log(f"hourly {log_fields} eta={eta} "
                     f"deadline={timestamp(born + self.cfg['deadline_hours'] * 3600)}")
            changes["last_summary"] = now
        self.change(**changes)
        if reason:
            return self.teardown(reason)
        if (sync_due and telemetry and phase not in ("launched", "launching")
                and now - state.get("last_sync_start", born) >= 1800):
            if sync_due():
                self.change(last_sync_start=now)
        return False


def workflow(run, actions, kill_token):
    expected = {"launch": "prepared", "provision": "launched", "preflight": "provisioned", "train": "ready"}
    with run.lock("workflow", nonblocking=True):
        if run.state()["phase"] != expected[actions[0]]:
            raise Failed("Current run phase does not accept the requested action")
        for action in actions:
            arguments = [kill_token] if action == "launch" else []
            try:
                getattr(run, action)(*arguments)
            except (Exception, KeyboardInterrupt):
                # The PC service retries failed or interrupted cleanup.
                if run.state()["phase"] != "prepared":
                    try:
                        run.teardown(f"{action}-failed")
                    except (Failed, OSError, ValueError, KeyError):
                        run.log("cleanup API failed; watchdog will retry")
                raise


def supervise(run, run_id):
    child = None

    def start_sync():
        nonlocal child
        if child is not None and child.poll() is None:
            return False
        env = {key: value for key, value in os.environ.items() if key not in TOKEN_NAMES}
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), run_id, "sync"],
                                 env=env, stdin=subprocess.DEVNULL)
        return True

    with run.lock("watchdog", nonblocking=True):
        while True:
            tick = time.monotonic()
            require_mount()
            try:
                if run.watchdog(sync_due=start_sync):
                    return
            except (Failed, OSError, ValueError, KeyError):
                run.log("watchdog check failed; will retry")
            # The second pass at cleanup also handles transient API errors quickly.
            interval = 30 if run.state().get("stop") else PERIOD
            time.sleep(max(1, interval - (time.monotonic() - tick)))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-file", type=Path)
    parser.add_argument("--kill-file", type=Path)
    parser.add_argument("run_id")
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("config", type=Path)
    watch = actions.add_parser("watchdog")
    watch.add_argument("--loop", action="store_true")
    for action in ("launch", "provision", "preflight", "train", "sync", "teardown", "run"):
        actions.add_parser(action)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.run_id):
        raise Failed("Run ID must be 1–32 lowercase letters, digits or hyphens")
    require_mount()
    root = RUNS / args.run_id
    if args.action == "prepare":
        Run.prepare(root, config(args.config))
        return
    needs_api = args.action != "sync"
    api = API(read_token(args.control_file, TOKEN_NAMES[0])) if needs_api else None
    run = Run(root, api)
    if args.action == "watchdog":
        if args.loop:
            supervise(run, args.run_id)
        else:
            run.watchdog()
        return
    if args.action == "sync":
        try:
            run.sync()
        except (Failed, OSError, ValueError):
            run.log("scheduled sync incomplete")
            raise
        return
    if args.action == "teardown":
        if not run.teardown("operator"):
            raise Failed("Cleanup pending; leave the watchdog running")
        return

    actions = ("launch", "provision", "preflight", "train") if args.action == "run" else (args.action,)
    kill_token = read_token(args.kill_file, TOKEN_NAMES[1]) if "launch" in actions else None
    workflow(run, actions, kill_token)


if __name__ == "__main__":
    try:
        main()
    except Failed as error:
        sys.exit(REDACT.sub("[redacted]", str(error)))
    except (OSError, ValueError, TypeError, KeyError, KeyboardInterrupt) as error:
        sys.exit(f"Cloud controller halted ({type(error).__name__}); check run state and watchdog log")
