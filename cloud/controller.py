#!/usr/bin/env python3
"""Run one Hy4 training attempt with a PC-owned DigitalOcean lease."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4
from urllib.parse import urlsplit
import sys
import time

from budget import Ledger, RUN_CAP, money
from lease import boothook
from transport import API, Failed, SSH, TOKEN_NAMES, command, protect_process, read_token

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LAB = Path("/run/media/adam-zhang/LAB")
PROJECT = LAB / "Projects/hy4-loop-adapter"
STATE = PROJECT / "state"
RUNS = STATE / "runs"
MAIN_CONTROLLER = PROJECT / "cloud/controller.py"
PILOT_STEPS = 150
CHECKPOINT = re.compile(r"hy4-step-([1-9][0-9]*)\.pt")
REMOTE = "/scratch/loop-pilot"
HOST = "/run/hy4-cloud"
TRAINER_CONFIG = "trainer/configs/hy4-flash-fp8-mi300x.json"
PERIOD = 300
CLEAN_CHECKS = 3
SWEEP_INTERVAL = 30
AMBIGUOUS_GRACE = 1800
REDACT = re.compile(r"(?i)(?:(?:dop|doo|dor)_v[0-9]+_|rpa_)[a-z0-9_-]+")


def timestamp(when):
    return datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="seconds")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def drive_temperatures():
    readings = []
    for node in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            name = (node / "name").read_text().strip()
            if name in ("nvme", "drivetemp"):
                location = node.resolve().parent.name
                temp = int((node / "temp1_input").read_text()) / 1000
                readings.append(f"{location}:{temp:.1f}C")
        except (OSError, ValueError):
            continue
    return ",".join(readings) or "unavailable"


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
    if cfg["budget_stage"] not in ("pilot", "full") or money(cfg["cap"]) > RUN_CAP:
        raise Failed("Use budget_stage pilot or full and a per-run cap up to $50")
    if type(cfg["scratch_min_bytes"]) is not int or cfg["scratch_min_bytes"] < 600_000_000_000:
        raise Failed("At least 600 GB of free scratch is required")
    if type(cfg["stop_after"]) is not int or not 11 <= cfg["stop_after"] <= 1200:
        raise Failed("Stop step must be between 11 and 1200")
    if bool(cfg["resume_run"]) != bool(cfg["resume_checkpoint"]):
        raise Failed("Specify both resume paths or neither")
    for field in ("shards", "tokenizer_dir", "resume_run", "resume_checkpoint"):
        if cfg[field] is not None:
            cfg[field] = str(Path(cfg[field]).expanduser().resolve())
    if not cfg["resume_run"] and (cfg["budget_stage"] != "pilot" or cfg["stop_after"] > PILOT_STEPS):
        raise Failed("A fresh run is a pilot and must stop by step 150")
    return cfg


def verify_resume(root, cfg, hashes):
    step = 0
    if bool(cfg["resume_run"]) != bool(cfg["resume_checkpoint"]):
        raise Failed("Specify both resume paths or neither")
    if cfg["resume_run"]:
        previous = Path(cfg["resume_run"])
        checkpoint = Path(cfg["resume_checkpoint"])
        match = CHECKPOINT.fullmatch(checkpoint.name)
        if (previous.parent != root.parent or previous == root or not match
                or checkpoint.parent != previous / "artifacts" or not checkpoint.is_file()):
            raise Failed("Resume requires a numbered checkpoint from a prior run in state/runs")
        prior_state = json.loads((previous / "state.json").read_text())
        verified = prior_state.get("verified_checkpoints", {}).get(checkpoint.name)
        if prior_state["phase"] != "deleted" or not verified:
            raise Failed("Resume requires a host-verified checkpoint from a completed cleanup")
        if hashes != json.loads((previous / "inputs.json").read_text()):
            raise Failed("Resume requires identical trainer, config, tokenizer and shard bytes")
        if digest(checkpoint) != verified or checkpoint.with_suffix(".pt.sha256").read_text().strip() != verified:
            raise Failed("Resume checkpoint failed its copy-back checksum")
        step = int(match.group(1))
    stage = "full" if step >= PILOT_STEPS else "pilot"
    if cfg["budget_stage"] != stage:
        raise Failed("Full budget requires a verified checkpoint at step 150 or later")
    if not cfg["stop_after"] > step or (stage == "pilot" and cfg["stop_after"] > PILOT_STEPS):
        raise Failed("Pilot attempts must stop by step 150 before continuing under the full budget")
    return stage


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
    return hashes


class Run:
    def __init__(self, root, api=None, ssh=None, clock=time.time):
        self.root = root
        self.api = api
        self.ssh_factory = ssh or (lambda ip: SSH(root, ip))
        self.clock = clock
        self.state_path = root / "state.json"
        self.cfg = json.loads((root / "config.json").read_text())
        self.ledger = Ledger(root.parent.parent, self.write_json)
        self.name = json.loads((root / "lease.json").read_text())["name"]

    @contextmanager
    def lock(self, name, nonblocking=False, wait=0):
        with (self.root / f"{name}.lock").open("a") as stream:
            deadline = time.monotonic() + wait
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.2)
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
        stage = verify_resume(root, cfg, hashes)
        Ledger(root.parent.parent, cls.write_json).check(stage, money(cfg["cap"]))
        root.parent.mkdir(exist_ok=True, mode=0o700)
        root.mkdir(mode=0o700)
        cls.write_json(root / "config.json", cfg)
        cls.write_json(root / "lease.json", {"name": "hy4-" + root.name + "-" + os.urandom(5).hex()})
        cls.write_json(root / "inputs.json", hashes)
        trainer_config["tokenizer_path"] = f"{REMOTE}/data/tokenizer"
        cls.write_json(root / "training-config.json", trainer_config)
        cls.write_json(root / "state.json", {"phase": "prepared"})
        command(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "hy4-run",
                 "-f", str(root / "identity")])
        (root / "identity").chmod(0o600)

    def resources(self, path, key):
        return [item for item in self.api.list(path, key)
                if item.get("name") == self.name or self.name in (item.get("tags") or [])]

    def provider_spend(self, now):
        balance = self.api.request("GET", "/v2/customers/my/balance")
        return {"month": timestamp(now)[:7], "usage": str(money(balance["month_to_date_usage"])),
                "balance": str(money(balance["account_balance"]))}

    def sample_spend(self, state, now):
        peak = money(state.get("provider_delta", "0"))
        try:
            balance = self.provider_spend(now)
            baseline = state.get("billing_baseline")
            if baseline and baseline["month"] == balance["month"]:
                peak = max(peak, money(balance["usage"]) - money(baseline["usage"]))
            self.change(provider_delta=str(peak), last_balance=balance)
        except (Failed, KeyError, ValueError, ArithmeticError):
            self.log("provider billing sample unavailable")
        return peak

    def estimate(self, elapsed):
        rate = sum(money(self.cfg[key]) for key in ("hourly_rate", "volume_hourly_rate"))
        return money(max(60, elapsed)) * rate / 3600

    def register_tag(self, name):
        path = f"/v2/tags/{name}"
        if self.api.request("GET", path, absent=True) is None:
            try:
                self.api.request("POST", "/v2/tags", {"name": name})
            except Failed:
                if self.api.request("GET", path, absent=True) is None:
                    raise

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
            stage = verify_resume(self.root, self.cfg, json.loads((self.root / "inputs.json").read_text()))
            cap = money(self.cfg["cap"])
            self.ledger.check(stage, cap)
            require_watchdog_service(self.root)
            if self.clock() - state.get("watchdog_seen", 0) > PERIOD + 30:
                raise Failed("Start the independent PC watchdog before launch")
            plan = next((item for item in self.api.list("/v2/sizes", "sizes")
                         if item["slug"] == self.cfg["size"]), None)
            if not plan or not plan["available"] or self.cfg["region"] not in plan["regions"]:
                raise Failed("Configured GPU plan is not available in this region")
            if money(plan["price_hourly"]) > money(self.cfg["hourly_rate"]):
                raise Failed("Provider quote exceeds the configured Droplet rate")
            image = self.api.request("GET", f"/v2/images/{self.cfg['image']}")["image"]
            if self.cfg["region"] not in image["regions"]:
                raise Failed("Configured base image is not available in this region")
            verify_delete_scopes(self.api, kill_token)
            baseline = self.provider_spend(self.clock())
            usage = money(baseline["usage"])
            self.ledger.check(stage, cap, usage)
            self.phase({"prepared"}, "launching", intent=self.clock(), billing_baseline=baseline)
            self.ledger.reserve(self.name, stage, cap, usage)
            self.change(tag_intent=self.clock())
            self.register_tag("hy4-pilot")
            self.register_tag(self.name)
            self.change(tag_registered=True)
            self.change(key_intent=self.clock())
            key = self.api.request("POST", "/v2/account/keys", {
                "name": self.name, "public_key": (self.root / "identity.pub").read_text().strip(),
            })["ssh_key"]
            self.change(key_id=key["id"])
            started = self.clock() + getattr(self.api, "positive_clock_offset", 0)
            hours = min(money(self.cfg["deadline_hours"]),
                        money(self.cfg["cap"]) * money("0.9") /
                        (money(self.cfg["hourly_rate"]) + money(self.cfg["volume_hourly_rate"])))
            deadline = started + float(hours * 3600)
            self.change(droplet_intent=self.clock(), lease_deadline=deadline)
            droplet = self.api.request("POST", "/v2/droplets", {
                "name": self.name, "region": self.cfg["region"], "size": self.cfg["size"],
                "image": self.cfg["image"], "ssh_keys": [key["id"]],
                "backups": False, "monitoring": False, "tags": ["hy4-pilot", self.name],
                "user_data": boothook(kill_token, started, deadline),
            }, timeout=60)["droplet"]
            born = datetime.fromisoformat(droplet["created_at"]).timestamp()
            self.change(droplet_id=droplet["id"], born=born,
                        clock_offset=self.api.positive_clock_offset)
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
                    ssh.call("systemctl", "is-active", "--quiet", "hy4-deadman.timer")
                    status = json.loads(self.remote("status", timeout=12))
                    if status["id"] != droplet["id"]:
                        raise Failed("Droplet metadata ID did not match")
                except (Failed, ValueError, KeyError, TypeError):
                    time.sleep(5)
                    continue
                break
            time.sleep(5)
        else:
            raise Failed("Droplet did not become reachable in the bootstrap window")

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
        ssh.copy(str(HERE / "probe.py"), f"{REMOTE}/repo/cloud/probe.py")
        for path in hashes:
            if path.startswith("data/"):
                ssh.copy(str(shard_path / Path(path).name), f"{REMOTE}/data/shards/", timeout=1200)
            elif path.startswith("tokenizer/"):
                ssh.copy(str(Path(self.cfg["tokenizer_dir"]) / Path(path).name), f"{REMOTE}/data/tokenizer/")
        ssh.copy(str(shard_path / "manifest.json"), f"{REMOTE}/out/dataset-manifest.json")
        ssh.copy(str(self.root / "inputs.json"), f"{REMOTE}/out/inputs.json")
        ssh.copy(str(self.root / "training-config.json"), f"{REMOTE}/repo/{TRAINER_CONFIG}")
        ssh.copy(str(self.root / "training-config.json"), f"{REMOTE}/out/training-config.json")
        if (REPO / ".git").exists():
            revision = command(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip() + b"\n"
        else:
            revision = f"inputs-sha256:{digest(self.root / 'inputs.json')}\n".encode()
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
        with self.lock("sync", nonblocking=True, wait=15 if final else 0):
            if final and self.state()["phase"] == "training":
                try:
                    self.remote("stop-train", timeout=32)
                except Failed:
                    pass
            try:
                self.remote("export", timeout=35 if final else 120)
            except Failed:
                self.log("adapter export unavailable; attempting checkpoint and log copy")
            ssh.copy(f"{REMOTE}/out/", str(files) + "/", pull=True,
                     timeout=105 if final else 1800)
            verified = {}
            for checkpoint in files.glob("hy4-step-*.pt"):
                checksum = checkpoint.with_suffix(".pt.sha256")
                if not checksum.is_file():
                    checkpoint.unlink()
                    continue
                expected = checksum.read_text().strip()
                if digest(checkpoint) != expected:
                    checkpoint.unlink()
                    checksum.unlink()
                    raise Failed("Remote checkpoint checksum verification failed")
                if CHECKPOINT.fullmatch(checkpoint.name):
                    verified[checkpoint.name] = expected
            self.change(verified_checkpoints=verified)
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
        try:
            clean = self.sweep(state)
        except Exception:
            self.change(clean_checks=0, clean_since=None, last_clean=None)
            raise
        if not clean:
            self.change(clean_checks=0, clean_since=None, last_clean=None)
            return False
        now = self.clock()
        last = state.get("last_clean")
        if last is not None and now - last < SWEEP_INTERVAL - 1:
            return False
        since = state.get("clean_since")
        since = now if since is None else since
        checks = state.get("clean_checks", 0) + 1
        self.change(clean_checks=checks, clean_since=since, last_clean=now)
        if checks < CLEAN_CHECKS or (self.ambiguous(state) and now - since < AMBIGUOUS_GRACE):
            return False
        state = self.state()
        peak = self.sample_spend(state, now) if state.get("billing_baseline") else money(0)
        bill_start = state.get("born", state.get("droplet_intent"))
        estimate = self.estimate(since - bill_start + max(
            state.get("clock_offset", 0), self.api.positive_clock_offset
        )) if bill_start is not None else money(0)
        self.ledger.settle(self.name, estimate, peak, required="tag_intent" in state)
        for name in ("identity", "identity.pub", "known_hosts", "known_hosts.old"):
            (self.root / name).unlink(missing_ok=True)
        self.change(phase="deleted", verified_absent_at=now)
        (self.root / "watchdog.done").touch(mode=0o600)
        self.log(f"API verified absence on {checks} checks; estimated spend=${estimate:.2f}")
        return True

    @staticmethod
    def ambiguous(state):
        return any(intent in state and resource not in state for intent, resource in (
            ("tag_intent", "tag_registered"), ("key_intent", "key_id"),
            ("droplet_intent", "droplet_id"),
        ))

    def sweep(self, state):
        """Delete known and discovered resources. A dirty sweep never counts as clean."""
        tag_path = f"/v2/tags/{self.name}"
        droplet_id = state.get("droplet_id")
        if droplet_id is not None:
            self.api.request("DELETE", f"/v2/droplets/{droplet_id}", absent=True)
        if state.get("droplet_intent") is not None:
            droplets = {item["id"]: item for item in self.resources("/v2/droplets", "droplets")}
            if droplets and "born" not in state:
                born = min(datetime.fromisoformat(item["created_at"]).timestamp()
                           for item in droplets.values())
                self.change(born=born)
            for rid in droplets.keys() - {droplet_id}:
                self.api.request("DELETE", f"/v2/droplets/{rid}", absent=True)
            if droplets or (droplet_id is not None and self.api.request(
                "GET", f"/v2/droplets/{droplet_id}", absent=True
            ) is not None):
                return False

        dirty = False
        tag = self.api.request("GET", tag_path, absent=True)
        if tag:
            tagged = tag["tag"]["resources"]
            # The tag endpoint includes the latest exact resource URI for each type.
            # Never follow an arbitrary API-provided path or a different origin.
            for kind, prefix in (("droplets", "/v2/droplets/"), ("volumes", "/v2/volumes/"),
                                 ("images", "/v2/images/"),
                                 ("volume_snapshots", "/v2/snapshots/"),
                                 ("databases", "/v2/databases/")):
                info = tagged.get(kind, {})
                if info.get("count"):
                    url = urlsplit(info.get("last_tagged_uri", ""))
                    if not re.fullmatch(re.escape(prefix) + r"[0-9a-fA-F-]+", url.path):
                        raise Failed("Unexpected resource URI from run tag")
                    self.api.request("DELETE", url.path, absent=True)
            dirty = bool(tagged["count"])
        volumes = {item["id"] for item in self.resources("/v2/volumes", "volumes")}
        keys = {item["id"] for item in self.resources("/v2/account/keys", "ssh_keys")}
        if state.get("key_id") is not None:
            keys.add(state["key_id"])
        for prefix, ids in (("/v2/volumes", volumes), ("/v2/account/keys", keys)):
            for rid in ids:
                self.api.request("DELETE", f"{prefix}/{rid}", absent=True)
                if self.api.request("GET", f"{prefix}/{rid}", absent=True) is not None:
                    dirty = True
        if volumes:
            dirty = True
        if dirty:
            return False
        # Retain the tag throughout the ambiguity window. Its absence is verified too.
        if (tag and state.get("clean_checks", 0) >= CLEAN_CHECKS - 1
                and (not self.ambiguous(state)
                     or self.clock() - state["clean_since"] >= AMBIGUOUS_GRACE)):
            self.api.request("DELETE", tag_path, absent=True)
            return self.api.request("GET", tag_path, absent=True) is None
        return True

    def watchdog(self, *, sync_due=None):
        now = self.clock()
        self.change(watchdog_seen=now)
        state = self.state()
        phase = state["phase"]
        if phase == "deleted":
            (self.root / "watchdog.done").touch(mode=0o600)
            return True
        if state.get("stop"):
            self.log(f"heartbeat phase={phase} cleanup=pending")
            return self.teardown(state["stop"])
        if "intent" not in state:
            self.log("heartbeat phase=prepared")
            return False

        born = state.get("born", state.get("droplet_intent", state["intent"]))
        elapsed = max(0, now - born + state.get("clock_offset", 0))
        spend = max(self.estimate(elapsed), self.sample_spend(state, now))
        reason = None
        if spend >= money(self.cfg["cap"]) * money("0.9"):
            reason = "spend-cap"
        elif (elapsed >= self.cfg["deadline_hours"] * 3600
              or now + state.get("clock_offset", 0) >= state.get("lease_deadline", math.inf)):
            reason = "wall-deadline"

        telemetry = {}
        if not reason and state.get("ip") and phase != "launching":
            try:
                telemetry = json.loads(self.remote("status", timeout=12))
                if (not isinstance(telemetry, dict) or telemetry.get("id") != state.get("droplet_id")
                        or type(telemetry.get("step")) is not int
                        or any(telemetry.get(field) is not None and (
                            type(telemetry[field]) not in (int, float)
                            or not math.isfinite(telemetry[field]) or telemetry[field] < 0
                        ) for field in ("tok_s", "window_tok_s", "gpu", "log_age"))):
                    raise Failed("Invalid Droplet telemetry")
                self.change(last_contact=now)
            except (Failed, ValueError):
                telemetry = {}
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
        if activity is not None and activity < 5 and not telemetry.get("loading", True):
            idle_since = now if idle_since is None else idle_since
            if (not reason and now - idle_since >= 1200
                    and (telemetry.get("log_age") or 0) >= 1800):
                reason = "idle-gpu"
        else:
            idle_since = None
        changes["idle_since"] = idle_since
        detached_at = state.get("train_since", 0)
        has_detached_step = state.get("has_detached_step") or telemetry.get("train_progress", False)
        if detached_at and not has_detached_step:
            progress_since, limit = detached_at, 2700
        else:
            progress_since, limit = max(last_step or 0, detached_at), 1800
        if has_detached_step and detached_at:
            changes["has_detached_step"] = True
        if not reason and progress_since and now - progress_since >= limit:
            reason = "no-new-step"
        log_fields = (f"droplet={state.get('droplet_id', '-')} phase={phase} "
                      f"uptime_min={elapsed / 60:.1f} spend=${spend:.2f}/${self.cfg['cap']:.2f} "
                      f"step={step or state.get('step', 0)} tok_s={telemetry.get('tok_s')} gpu={activity}")
        self.log(f"heartbeat {log_fields} stop={reason or '-'}")
        if now - state.get("last_summary", born) >= 3600:
            speed = telemetry.get("tok_s")
            remaining = max(0, self.cfg["stop_after"] - max(step, state.get("step", 0)))
            eta = timestamp(now + remaining * 32768 / speed) if speed and speed > 0 else "unknown"
            balance = self.state().get("last_balance", {}).get("balance", "unknown")
            deadline = state.get("lease_deadline", born + self.cfg["deadline_hours"] * 3600)
            self.log(f"hourly {log_fields} eta={eta} balance={balance} drive_temps={drive_temperatures()} "
                     f"deadline={timestamp(deadline)}")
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
            except Exception:
                run.log("watchdog check failed; will retry")
            # The second pass at cleanup also handles transient API errors quickly.
            interval = 30 if run.state().get("stop") else PERIOD
            time.sleep(max(1, interval - (time.monotonic() - tick)))


def verify_delete_scopes(api, kill_token):
    api.request("GET", "/v2/volumes?per_page=1")
    api.request("GET", "/v2/account/keys?per_page=1")
    kill_api = API(kill_token, api.base)
    kill_api.request("GET", "/v2/droplets?per_page=1")
    for client, path in ((kill_api, "/v2/droplets/0"), (api, "/v2/droplets/0"),
                         (api, "/v2/account/keys/0"), (api, f"/v2/volumes/{uuid4()}")):
        if client.request("GET", path, absent=True) is not None:
            raise Failed("Permission probe target unexpectedly exists")
        client.request("DELETE", path, absent=True)


def watchdog_unit(root):
    return root / f"hy4-watch-{root.name}.service"


def require_watchdog_service(root):
    unit = watchdog_unit(root)
    try:
        if not unit.is_file():
            raise Failed("Missing watchdog unit file")
        prefix = ["systemctl", "--user"]
        if command([*prefix, "is-enabled", unit.name]).strip() != b"enabled":
            raise Failed("Watchdog is not persistently enabled")
        fragment = command([*prefix, "show", "-p", "FragmentPath", "--value", unit.name]).decode().strip()
        if not fragment or Path(fragment).resolve() != unit.resolve():
            raise Failed("Watchdog service is not linked to this run's installed unit")
        command([*prefix, "is-active", "--quiet", unit.name])
    except (Failed, OSError, ValueError):
        raise Failed("Install and enable the persistent PC watchdog before launch") from None


def install_watchdog(root, control_file):
    if not control_file:
        raise Failed("Persistent watchdog requires a durable --control-file")
    control_file = control_file.resolve(strict=True)
    read_token(control_file)
    fs = command(["findmnt", "-n", "-o", "FSTYPE", "--target", str(control_file)]).strip()
    if fs in (b"tmpfs", b"ramfs"):
        raise Failed("Persistent control-token file must survive PC reboot")
    uid = str(os.getuid())
    if command(["loginctl", "show-user", uid, "-p", "Linger", "--value"]).strip() != b"yes":
        raise Failed("Enable user-systemd lingering before installing the watchdog")
    if not (root / "state.json").is_file() or (root / "watchdog.done").exists():
        raise Failed("Watchdog installation requires a prepared or active run")

    def quote(argument):
        # systemd command line syntax uses double quotes, and expands % and $.
        value = str(argument).replace("%", "%%").replace("$", "$$")
        return json.dumps(value, ensure_ascii=False)

    argv = ("/usr/bin/systemd-inhibit", "--what=sleep:idle:handle-lid-switch", "--mode=block",
            "--why=Hy4 DigitalOcean run", "/usr/bin/python3", MAIN_CONTROLLER,
            "--control-file", control_file, root.name, "watchdog", "--loop")
    marker = str(root / "watchdog.done").replace("%", "%%")
    unit = watchdog_unit(root)
    unit.write_text("[Unit]\nDescription=Hy4 DigitalOcean watchdog\n"
                    f"ConditionPathExists=!{marker}\nStartLimitIntervalSec=0\n"
                    "[Service]\nType=exec\nRestart=on-failure\nRestartSec=10s\n"
                    "ExecStart=" + " ".join(map(quote, argv)) + "\n"
                    "[Install]\nWantedBy=default.target\n")
    command(["systemctl", "--user", "enable", "--now", str(unit)], timeout=30)


def main():
    os.umask(0o077)
    protect_process()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-file", type=Path)
    parser.add_argument("--kill-file", type=Path)
    parser.add_argument("--init-ledger", action="store_true")
    parser.add_argument("--check-delete-scopes", action="store_true")
    parser.add_argument("run_id", nargs="?")
    actions = parser.add_subparsers(dest="action")
    prepare = actions.add_parser("prepare")
    prepare.add_argument("config", type=Path)
    watch = actions.add_parser("watchdog")
    watch.add_argument("--loop", action="store_true")
    for action in ("launch", "provision", "preflight", "train", "sync", "teardown", "sweep", "run",
                   "install-watchdog"):
        actions.add_parser(action)
    args = parser.parse_args()
    require_mount()
    if args.init_ledger or args.check_delete_scopes:
        if args.run_id or args.action or (args.init_ledger and args.check_delete_scopes):
            parser.error("Use --init-ledger or --check-delete-scopes as a standalone command")
        if args.init_ledger:
            Ledger(STATE, Run.write_json).initialize()
        else:
            api = API(read_token(args.control_file, TOKEN_NAMES[0]))
            verify_delete_scopes(api, read_token(args.kill_file, TOKEN_NAMES[1]))
            print("Absent-target probes completed; confirm provider scope ordering before rental")
        return
    if not args.action or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", args.run_id or ""):
        parser.error("Supply a run ID (1–32 lowercase letters, digits or hyphens) and action")
    root = RUNS / args.run_id
    if args.action == "prepare":
        Run.prepare(root, config(args.config))
        return
    if args.action == "install-watchdog":
        install_watchdog(root, args.control_file)
        return
    if args.action == "watchdog" and json.loads((root / "state.json").read_text())["phase"] == "deleted":
        (root / "watchdog.done").touch(mode=0o600)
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
    if args.action in ("teardown", "sweep"):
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
