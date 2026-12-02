"""Loopback-only REST and process-shim integration tests."""
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from budget import Ledger, money
from controller import HERE, MAIN_CONTROLLER, Run, config, install_watchdog, main
from controller import require_watchdog_service, watchdog_unit, workflow
from host import deadman, measured_steps, status
from transport import API, Failed, SSH, read_token

CTRL = b"dop_v1_" + b"c" * 64
KILL = b"dop_v1_" + b"d" * 64
EPOCH = 1_800_000_000


class Ocean:
    def __init__(self):
        self.resources = {"droplets": {}, "ssh_keys": {}, "volumes": {}}
        self.lock = threading.Lock()
        self.reject_create_response = False
        self.hidden = False
        self.delete_faults = []
        self.tags = set()
        self.payload = None
        self.usage = "0"
        self.quote = 2.59
        self.kill_read_only = False

    def handle(self, method, path, auth, body):
        with self.lock:
            return self.route(method, path, auth, body)

    def route(self, method, path, auth, body):
        parts = urlsplit(path).path.split("/")[2:]
        kind, *rest = parts
        if auth != b"Bearer " + CTRL and not (
            auth == b"Bearer " + KILL and kind == "droplets" and method in ("GET", "DELETE")
        ):
            return 403, {}
        if method == "DELETE" and auth == b"Bearer " + KILL and self.kill_read_only:
            return 403, {}
        if kind == "customers":
            return 200, {"month_to_date_usage": self.usage, "account_balance": "-50.00"}
        if kind == "tags":
            if method == "POST":
                self.tags.add(body["name"])
                return 201, {"tag": {"name": body["name"]}}
            name = rest[0]
            if name not in self.tags:
                return 404, {}
            if method == "DELETE":
                self.tags.remove(name)
                return 204, None
            tagged = {"count": 0}
            for resource_kind, resources in self.resources.items():
                matched = [item for item in resources.values() if name in item.get("tags", ())]
                if matched and not (resource_kind == "droplets" and self.hidden):
                    tagged["count"] += len(matched)
                    tagged[resource_kind] = {"count": len(matched), "last_tagged_uri":
                                             f"http://127.0.0.1/v2/{resource_kind}/{matched[-1]['id']}"}
            return 200, {"tag": {"resources": tagged}}
        if kind == "sizes":
            return 200, {"sizes": [{"slug": "gpu-mi300x1-192gb", "available": True,
                                    "regions": ["atl1"], "price_hourly": self.quote}]}
        if kind == "images":
            assert rest == ["gpu-amd-base"]
            return 200, {"image": {"regions": ["atl1"]}}
        if kind == "account":
            assert rest.pop(0) == "keys"
            kind = "ssh_keys"
        resources = self.resources[kind]
        singular = {"droplets": "droplet", "ssh_keys": "ssh_key", "volumes": "volume"}[kind]
        if method == "POST":
            rid = len(resources) + 101
            entry = {"id": rid, "name": body["name"]}
            if kind == "droplets":
                assert body["ssh_keys"] == [101]
                assert body["size"] == "gpu-mi300x1-192gb" and not body["backups"]
                assert body["tags"] == ["hy4-pilot", body["name"]]
                assert set(body["tags"]) <= self.tags
                self.payload = body["user_data"]
                entry["tags"] = body["tags"]
                entry.update(created_at=datetime.fromtimestamp(EPOCH, timezone.utc).isoformat(),
                             status="active", networks={"v4": [
                                 {"type": "public", "ip_address": "127.0.0.1"}]})
            resources[str(rid)] = entry
            if kind == "droplets" and self.reject_create_response:
                return 503, {}
            return 201, {singular: entry}
        if not rest:
            return 200, {kind: [] if kind == "droplets" and self.hidden else list(resources.values())}
        key = rest[0]
        if key not in resources:
            return 404, {}
        if method == "DELETE":
            if kind == "droplets" and self.delete_faults:
                return self.delete_faults.pop(0), None
            del resources[key]
            return 204, None
        return 200, {singular: resources[key]}


class Handler(BaseHTTPRequestHandler):
    def request_json(self):
        if self.path == "/metadata/v1/id":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"101")
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        code, body = self.server.ocean.handle(self.command, self.path,
                                             self.headers.get("Authorization", "").encode(),
                                             json.loads(raw) if raw else None)
        self.send_response(code)
        self.end_headers()
        if body is not None:
            self.wfile.write(json.dumps(body).encode())

    do_GET = do_POST = do_DELETE = request_json

    def log_message(self, *args):
        pass


class Lifecycle(unittest.TestCase):
    def setUp(self):
        cache = HERE.parent / ".cache"
        cache.mkdir(exist_ok=True)
        temporary = TemporaryDirectory(dir=cache)
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.node = self.tmp / "node"
        self.node.mkdir()
        config_value = json.loads((HERE / "config.example.json").read_text())
        shards = self.tmp / "shards"
        shards.mkdir()
        row = {"length": 2, "prompt_len": 1, "ids": [1, 120030], "loss_mask": [0, 1],
               "teacher_span": [1, 2], "split": "train"}
        (shards / "train-000.jsonl").write_text(json.dumps(row) + "\n")
        hashes = {"tokenizer.json": hashlib.sha256(b"{}").hexdigest()}
        tokenizer = self.tmp / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer.json").write_bytes(b"{}")
        manifest = {
            "format": "loop-distill-jsonl-v1", "sequence_length": 2, "pad_id": 0, "stop_id": 120030,
            "tokenizer": hashes, "counts": {"train": 1},
            "tokenizer_fingerprint": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            "shards": [{"path": "train-000.jsonl", "split": "train", "active_tokens": 2, "rows": 1}],
        }
        (shards / "manifest.json").write_text(json.dumps(manifest))
        config_value.update(shards=str(shards), tokenizer_dir=str(tokenizer))
        config_path = self.tmp / "config.json"
        config_path.write_text(json.dumps(config_value))
        self.cfg = config(config_path)
        self.now = EPOCH
        self.ledger_dir = self.tmp / "state"
        self.run_path = self.ledger_dir / "runs/run"
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        Ledger(self.ledger_dir, Run.write_json).initialize()
        Run.prepare(self.run_path, self.cfg)
        service = patch("controller.require_watchdog_service", return_value=None)
        self.addCleanup(service.stop)
        self.service = service.start()
        self.ocean = Ocean()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.ocean = self.ocean
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        self.ssh = HERE / "tests/fake_node.py"
        self.rsync = self.tmp / "fake-rsync"
        self.rsync.symlink_to(self.ssh)
        self.env = patch.dict(os.environ, {"HY4_FAKE_NODE": str(self.node),
                                          "HY4_DO_CONTROL_TOKEN": CTRL.decode(),
                                          "HY4_DO_KILL_TOKEN": KILL.decode()})
        self.env.start()
        self.addCleanup(self.env.stop)
        (self.node / "issued-kill-token").write_bytes(KILL)
        self.run = self.connect(self.run_path)
        self.run.watchdog()
        self.addCleanup(self.scan_logs)

    def connect(self, root):
        return Run(root, API(CTRL, self.base),
                   lambda ip: SSH(root, ip, str(self.ssh), str(self.rsync)),
                   clock=lambda: self.now)

    def scan_logs(self):
        for log in self.tmp.rglob("*.log"):
            self.assertNotRegex(log.read_bytes(), rb"(?i)((dop|doo|dor)_v\d+_|rpa_)[a-z0-9_-]+")

    def start(self):
        workflow(self.run, ("launch", "provision", "preflight", "train"), KILL)

    def tick(self, elapsed, **status):
        self.now = EPOCH + elapsed
        telemetry = {"id": 101, "step": 0, "tok_s": None, "window_tok_s": None, "gpu": 85,
                     "train_exit": None, "loading": False, "train_progress": True, "log_age": 0}
        telemetry.update(status)
        (self.node / "telemetry.json").write_text(json.dumps(telemetry))
        return self.run.watchdog()

    def deleted(self, reason):
        for _ in range(6):
            if self.run.state()["phase"] == "deleted":
                break
            self.tick(self.now - EPOCH + 30)
        state = self.run.state()
        self.assertEqual((state["phase"], state["stop"]), ("deleted", reason))
        self.assertFalse((self.run_path / "identity").exists())
        self.assertFalse(self.ocean.resources["droplets"])
        self.assertFalse(self.ocean.resources["ssh_keys"])

    def test_full_lifecycle_with_sync_and_resume(self):
        self.start()
        self.assertEqual(self.run.state()["phase"], "training")
        self.assertEqual((self.run_path / "identity").stat().st_mode & 0o777, 0o600)
        out = self.node / "scratch/loop-pilot/out"
        (out / "hy4-step-25.pt").write_text("fake checkpoint")
        self.tick(1800, step=25, tok_s=400)
        synced = []
        self.run.watchdog(sync_due=lambda: synced.append(self.run.sync()) or True)
        self.assertEqual(len(synced), 1)
        self.assertTrue((self.run_path / "artifacts/adapter-25/SHA256SUMS").is_file())
        self.ocean.resources["volumes"] = {
            "303f71a0-a000-4000-a000-000000000001": {
                "id": "303f71a0-a000-4000-a000-000000000001",
                "name": "renamed", "tags": [self.run.name],
            },
            "foreign": {"id": "foreign", "name": "other-project"},
        }
        (out / "hy4-step-150.pt").write_text("fake optimizer at 150")
        self.tick(3600, step=150, tok_s=370, train_exit="0")
        self.deleted("completed")
        self.assertIn("hourly", (self.run_path / "watchdog.log").read_text())
        self.assertTrue(self.run.state()["final_sync_ok"])
        self.assertEqual(list(self.ocean.resources["volumes"]), ["foreign"])

        previous = self.run_path
        self.run_path = self.run_path.parent / "continued"
        cfg = dict(self.cfg, budget_stage="full", stop_after=1200, resume_run=str(previous),
                   resume_checkpoint=str(previous / "artifacts/hy4-step-150.pt"))
        Run.prepare(self.run_path, cfg)
        self.node.rename(self.tmp / "previous-node")
        self.node.mkdir()
        (self.node / "issued-kill-token").write_bytes(KILL)
        self.run = self.connect(self.run_path)
        self.now = EPOCH
        self.run.watchdog()
        self.start()
        self.assertEqual(self.run.state()["phase"], "training")
        self.assertTrue((self.node / "scratch/loop-pilot/resume.pt").is_file())
        self.run.teardown("operator")
        self.deleted("operator")

    def test_spend_cap_with_volume_cost(self):
        self.run.cfg.update(hourly_rate=2.59, volume_hourly_rate=1, cap=3.98)
        self.start()
        self.tick(3600, step=19)
        self.deleted("spend-cap")

    def test_wall_deadline(self):
        self.run.cfg["deadline_hours"] = 1
        self.start()
        self.tick(3600, step=19)
        self.deleted("wall-deadline")

    def test_gpu_idle(self):
        self.start()
        self.tick(300, step=10, gpu=0, loading=True, log_age=1800)
        self.tick(1500, step=11, gpu=0, loading=True, log_age=1800)
        self.tick(1800, step=12, gpu=0, log_age=60)
        self.tick(3000, step=15, gpu=2, log_age=1200)
        self.assertIsNone(self.run.state().get("stop"))
        self.tick(3600, step=16, gpu=4, log_age=1800)
        self.deleted("idle-gpu")

    def test_no_new_step(self):
        self.start()
        self.tick(300, step=10)
        self.tick(2099, step=10)
        self.assertEqual(self.run.state()["phase"], "training")
        self.tick(2100, step=10)
        self.deleted("no-new-step")

    def test_first_detached_step_gets_load_grace(self):
        self.start()
        self.tick(1800, step=10, loading=True, train_progress=False)
        self.tick(2699, step=10, loading=True, train_progress=False)
        self.assertIsNone(self.run.state().get("stop"))
        self.tick(2700, step=10, loading=True, train_progress=False)
        self.deleted("no-new-step")

    def test_low_throughput_after_warmup(self):
        self.start()
        self.tick(600, step=9, tok_s=20)
        self.assertEqual(self.run.state()["phase"], "training")
        self.tick(900, step=10, tok_s=205, window_tok_s=199.5)
        self.deleted("low-throughput")

    def test_three_hours_to_first_finite_step(self):
        workflow(self.run, ("launch", "provision"), KILL)
        self.tick(10799)
        self.assertEqual(self.run.state()["phase"], "provisioned")
        self.tick(10800)
        self.deleted("no-training-within-three-hours")

    def test_unreachable_and_copy_failure(self):
        self.start()
        (self.node / "unreachable").touch()
        (self.node / "fail-copy").touch()
        self.tick(1800)
        self.deleted("unreachable")
        self.assertFalse(self.run.state()["final_sync_ok"])

    def test_failed_preflight(self):
        (self.node / "fail-preflight").touch()
        with self.assertRaises(Failed):
            self.start()
        self.deleted("preflight-failed")
        self.assertTrue((self.run_path / "artifacts/fp8-preflight.log").is_file())

    def test_detached_failure(self):
        self.start()
        self.tick(300, step=5, train_exit="1")
        self.deleted("training-failed")

    def test_ambiguous_create_is_reconciled(self):
        self.ocean.reject_create_response = True
        self.ocean.hidden = True
        with self.assertRaises(Failed):
            self.start()
        self.assertEqual(self.run.state()["stop"], "launch-failed")
        for elapsed in (30, 60, 900, 1200):
            self.assertFalse(self.tick(elapsed))
        self.assertTrue(self.ocean.resources["droplets"])
        self.ocean.hidden = False
        # Even a renamed Droplet is caught by its unique run tag.
        self.ocean.resources["droplets"]["101"]["name"] = "renamed"
        self.assertFalse(self.tick(1230))
        self.assertFalse(self.ocean.resources["droplets"])
        self.assertFalse(self.tick(1260))
        self.assertFalse(self.tick(3059))
        self.assertTrue(self.tick(3090))
        self.deleted("launch-failed")

    def test_boot_lease_deletes_without_ssh_and_survives_reboot(self):
        self.ocean.reject_create_response = True
        self.ocean.hidden = True
        with self.assertRaises(Failed):
            self.start()
        self.assertFalse((self.node / "subprocess.log").exists())
        host = self.node / "run/hy4-cloud"
        durable = self.node / "var/lib/hy4-cloud"
        units = self.node / "run/systemd/system"
        units.mkdir(parents=True)
        binaries = self.tmp / "bin"
        binaries.mkdir()
        (binaries / "findmnt").write_text("#!/bin/sh\necho tmpfs\n")
        (binaries / "systemctl").write_text("#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$HY4_FAKE_NODE/boot.log\"\n")
        for binary in binaries.iterdir():
            binary.chmod(0o700)
        script = self.ocean.payload
        for source, target in (("/run/hy4-cloud", host), ("/run/systemd/system", units),
                               ("/var/lib/hy4-cloud", durable)):
            script = script.replace(source, str(target))
        env = {name: value for name, value in os.environ.items() if not name.startswith("HY4_DO_")}
        env["PATH"] = str(binaries) + ":" + os.environ["PATH"]
        # Execute the exact shell payload with sandbox paths and systemctl stubbed.
        def boot_it():
            subprocess.run(["sh"], input=script, text=True, env=env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertEqual(read_token(host / "kill-token"), KILL)
            self.assertIn("start --no-block hy4-deadman.timer", (self.node / "boot.log").read_text())

        boot_it()
        api = API(read_token(host / "kill-token"), self.base)
        self.assertFalse(deadman(host, EPOCH + 1799, api))
        shutil.rmtree(host)
        boot_it()
        self.assertTrue(deadman(host, EPOCH + 1800, api, self.base + "/metadata/v1/id"))
        self.assertFalse(self.ocean.resources["droplets"])

    def test_deadman_wall_deadline_even_with_recent_pulse(self):
        self.run.cfg["deadline_hours"] = 1
        workflow(self.run, ("launch",), KILL)
        host = self.node / "run/hy4-cloud"
        host.mkdir(parents=True)
        (host / "lease").write_text(json.dumps({"id": 101, "deadline": EPOCH + 3600}))
        (host / "pulse").write_text(str(EPOCH + 3599))
        api = API(KILL, self.base)
        self.assertTrue(deadman(host, EPOCH + 3600, api))
        self.assertFalse(self.ocean.resources["droplets"])
        self.run.teardown("host-deadman")
        self.deleted("host-deadman")

    def test_sweep_retries_faults_and_requires_three_clean_ticks(self):
        self.start()
        self.ocean.delete_faults = [429, 204]
        with self.assertRaisesRegex(Failed, "429"):
            self.run.teardown("operator")
        self.assertEqual(self.run.state()["clean_checks"], 0)
        self.assertFalse(self.tick(30))
        self.assertFalse(self.tick(60))
        self.assertFalse(self.tick(90))
        self.assertFalse(self.tick(90))
        self.assertTrue(self.tick(120))
        self.deleted("operator")

    def test_admission_checks_quote_and_kill_scope(self):
        self.ocean.quote = 2.60
        with self.assertRaisesRegex(Failed, "quote"):
            self.run.launch(KILL)
        self.ocean.quote = 2.59
        self.ocean.kill_read_only = True
        with self.assertRaisesRegex(Failed, "403"):
            self.run.launch(KILL)
        self.assertFalse(self.ocean.resources["droplets"])
        self.assertFalse(self.ocean.resources["ssh_keys"])

    def test_bootstrap_timeout(self):
        workflow(self.run, ("launch",), KILL)
        self.run.change(phase="launching")
        self.tick(900)
        self.deleted("bootstrap-timeout")

    def test_provider_usage_counts_toward_cap_and_ledger(self):
        self.start()
        self.ocean.usage = "45.10"
        self.tick(300, step=15)
        self.deleted("spend-cap")
        row = json.loads((self.ledger_dir / "ledger.json").read_text())[self.run.name]
        self.assertEqual((row["status"], row["charged"]), ("settled", "45.10"))

    def test_ledger_checks_pilot_and_project_and_serializes_reservations(self):
        ledger = Ledger(self.ledger_dir, Run.write_json)
        ledger.reserve("p1", "pilot", money(50))
        ledger.reserve("p2", "pilot", money(50))
        with self.assertRaisesRegex(Failed, "pilot budget"):
            ledger.reserve("p3", "pilot", money(1))
        ledger.settle("p1", money("20.11"), money("0"))
        ledger.reserve("p3", "pilot", money(29))
        for i in range(5):
            ledger.reserve(f"f{i}", "full", money(50))
        with self.assertRaisesRegex(Failed, "project budget"):
            ledger.reserve("f5", "full", money(1))
        separate = self.tmp / "parallel"
        separate.mkdir()
        concurrent = Ledger(separate, Run.write_json)
        concurrent.initialize()
        concurrent.reserve("existing", "pilot", money(50))
        barrier = threading.Barrier(2)
        results = []

        def reserve(name):
            barrier.wait()
            try:
                concurrent.reserve(name, "pilot", money(50))
                results.append("reserved")
            except Failed:
                results.append("rejected")

        workers = [threading.Thread(target=reserve, args=(name,)) for name in ("race-a", "race-b")]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertCountEqual(results, ["reserved", "rejected"])

    def test_watchdog_unit_is_enabled_and_reusable_after_restart(self):
        token = self.tmp / "control"
        token.write_bytes(CTRL)
        results = [b"ext4", b"yes", b""]
        with patch("controller.command", side_effect=results) as fake:
            install_watchdog(self.run_path, token)
        unit = self.run_path / "hy4-watch-run.service"
        text = unit.read_text()
        self.assertIn("WantedBy=default.target", text)
        self.assertIn("systemd-inhibit", text)
        self.assertIn("--what=sleep:idle:handle-lid-switch", text)
        self.assertIn(str(MAIN_CONTROLLER), text)
        if MAIN_CONTROLLER != HERE / "controller.py":
            self.assertNotIn(str(HERE / "controller.py"), text)
        self.assertIn(str(token), text)
        self.assertNotIn(CTRL.decode(), text)
        self.assertEqual(fake.call_args.args[0], ["systemctl", "--user", "enable", "--now", str(unit)])
        self.start()
        self.run = self.connect(self.run_path)
        self.assertFalse(self.tick(300, step=17))
        self.assertEqual(self.run.state()["step"], 17)
        self.run.teardown("operator")
        self.deleted("operator")

    def test_watchdog_service_must_be_enabled_active_and_installed(self):
        self.service.side_effect = require_watchdog_service
        self.assertGreater(self.run.state()["watchdog_seen"], 0)
        with self.assertRaisesRegex(Failed, "persistent PC watchdog"):
            self.run.launch(KILL)
        unit = watchdog_unit(self.run_path)
        unit.touch()
        for responses in ([b"enabled-runtime"], [b"enabled", b"/other.service"],
                          [b"enabled", str(unit).encode(), Failed("inactive")]):
            with patch("controller.command", side_effect=responses):
                with self.assertRaisesRegex(Failed, "persistent PC watchdog"):
                    self.run.launch(KILL)
        self.assertFalse(self.ocean.tags)
        with patch("controller.command", side_effect=[b"enabled", str(unit).encode(), b""]):
            require_watchdog_service(self.run_path)

    def test_ledger_init_is_explicit_and_once_only(self):
        new_state = self.tmp / "new-state"
        with self.assertRaisesRegex(Failed, "initialize"):
            Ledger(new_state, Run.write_json).check("pilot", money(50))
        with patch("controller.STATE", new_state), patch("controller.require_mount"), patch(
            "sys.argv", ["controller.py", "--init-ledger"]
        ):
            main()
            self.assertEqual((new_state / "ledger.json").read_text().strip(), "{}")
            with self.assertRaisesRegex(Failed, "already initialized"):
                main()
            (new_state / "ledger.json").unlink()
            with self.assertRaisesRegex(Failed, "already initialized"):
                main()
        (new_state / "ledger.initialized").unlink()
        (new_state / "runs/past").mkdir(parents=True)
        with self.assertRaisesRegex(Failed, "history"):
            Ledger(new_state, Run.write_json).initialize()

    def test_launch_rejects_missing_malformed_and_stale_ledger(self):
        ledger = self.ledger_dir / "ledger.json"
        ledger.unlink()
        for body in (None, "{", '{"broken": {"stage": "pilot", "charged": "NaN", "status": "settled"}}'):
            if body is not None:
                ledger.write_text(body)
            with self.assertRaisesRegex(Failed, "Budget ledger"):
                self.run.launch(KILL)
        ledger.write_text("{}")
        other = self.run_path.parent / "other"
        other.mkdir()
        (other / "state.json").write_text('{"tag_intent": 1}')
        (other / "lease.json").write_text('{"name": "old-run"}')
        with self.assertRaisesRegex(Failed, "history disagrees"):
            self.run.launch(KILL)
        self.assertFalse(self.ocean.tags)

    def test_provider_spend_prevents_new_reservation(self):
        self.ocean.usage = "50.01"
        with self.assertRaisesRegex(Failed, "pilot budget"):
            self.run.launch(KILL)
        self.assertFalse(self.ocean.tags)
        self.assertEqual(self.run.state()["phase"], "prepared")

    def test_151_step_config_cannot_charge_unfinished_pilot_to_full_budget(self):
        self.run.cfg.update(budget_stage="full", stop_after=151)
        with self.assertRaisesRegex(Failed, "verified checkpoint"):
            self.run.launch(KILL)
        self.run.cfg.update(budget_stage="pilot", stop_after=150)
        self.start()
        out = self.node / "scratch/loop-pilot/out"
        (out / "hy4-step-125.pt").write_text("fake optimizer at 125")
        self.run.teardown("operator")
        self.deleted("operator")
        previous = self.run_path
        checkpoint = previous / "artifacts/hy4-step-125.pt"
        cfg = dict(self.cfg, budget_stage="full", stop_after=151, resume_run=str(previous),
                   resume_checkpoint=str(checkpoint))
        with self.assertRaisesRegex(Failed, "verified checkpoint at step 150"):
            Run.prepare(previous.parent / "unfinished-to-full", cfg)
        renamed = checkpoint.with_name("hy4-step-150.pt")
        checkpoint.rename(renamed)
        checkpoint.with_suffix(".pt.sha256").rename(renamed.with_suffix(".pt.sha256"))
        with self.assertRaisesRegex(Failed, "host-verified"):
            Run.prepare(previous.parent / "renamed", dict(cfg, resume_checkpoint=str(renamed)))

    def test_host_telemetry_uses_first_ten_and_exempts_load(self):
        host = self.node / "run/hy4-cloud"
        host.mkdir(parents=True)
        (host / "lease").write_text(json.dumps({"id": 101, "deadline": EPOCH + 3600}))
        (host / "pulse").write_text(str(EPOCH))
        out = self.node / "out"
        out.mkdir()
        (out / "train.started").touch()
        with patch("host.time.time", return_value=EPOCH + 10), patch("host.subprocess.run"):
            self.assertTrue(status(host, out)["loading"])
        rows = [{"step": n, "tokens": 500 if n <= 10 else 1, "seconds": 1,
                 "loss": 1, "tokens_per_second": 500 if n <= 10 else 1} for n in range(1, 13)]
        (out / "train.log").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (out / "train.exit").write_text("0")
        with patch("host.time.time", return_value=EPOCH + 20):
            result = status(host, out)
        self.assertFalse(result["loading"])
        self.assertEqual((result["step"], result["window_tok_s"], result["train_exit"]), (12, 500, "0"))

    def test_token_permissions_and_step_parser(self):
        token_path = self.tmp / "token"
        token_path.write_bytes(CTRL)
        self.assertEqual(read_token(token_path), CTRL)
        token_path.chmod(0o644)
        with self.assertRaises(Failed):
            read_token(token_path)
        log = self.tmp / "train.log"
        log.write_text('adapter init\n{"step": 1, "loss": NaN, "tokens": 10, "seconds": 1}\n'
                       '{"step": 2, "loss": 1, "tokens": 10, "seconds": 1}\n{"step":')
        self.assertEqual([row["step"] for row in measured_steps(log)], [2])


if __name__ == "__main__":
    (HERE.parent / ".cache").mkdir(exist_ok=True)
    unittest.main(verbosity=2)
