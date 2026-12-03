"""Loopback-only REST and process-shim integration tests."""
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from controller import HERE, Run, config, workflow
from host import deadman, measured_steps
from transport import API, Failed, SSH, read_token

CTRL = b"dop_v1_" + b"c" * 64
KILL = b"dop_v1_" + b"d" * 64
EPOCH = 1_800_000_000


class Ocean:
    def __init__(self):
        self.resources = {"droplets": {}, "ssh_keys": {}, "volumes": {}}
        self.lock = threading.Lock()
        self.reject_create_response = False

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
        if kind == "sizes":
            return 200, {"sizes": [{"slug": "gpu-mi300x1-192gb", "available": True,
                                    "regions": ["atl1"], "price_hourly": 2.59}]}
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
                entry.update(created_at=datetime.fromtimestamp(EPOCH, timezone.utc).isoformat(),
                             status="active", networks={"v4": [
                                 {"type": "public", "ip_address": "127.0.0.1"}]})
            resources[str(rid)] = entry
            if kind == "droplets" and self.reject_create_response:
                return 503, {}
            return 201, {singular: entry}
        if not rest:
            return 200, {kind: list(resources.values())}
        key = rest[0]
        if key not in resources:
            return 404, {}
        if method == "DELETE":
            del resources[key]
            return 204, None
        return 200, {singular: resources[key]}


class Handler(BaseHTTPRequestHandler):
    def request_json(self):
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
        temporary = TemporaryDirectory(dir=HERE.parent / ".cache")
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
        self.run_path = self.tmp / "run"
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        Run.prepare(self.run_path, self.cfg)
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
        telemetry = {"step": 0, "tok_s": None, "window_tok_s": None, "gpu": 85, "train_exit": None}
        telemetry.update(status)
        (self.node / "telemetry.json").write_text(json.dumps(telemetry))
        return self.run.watchdog()

    def deleted(self, reason):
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
            "managed": {"id": "managed", "name": self.run.name},
            "foreign": {"id": "foreign", "name": "other-project"},
        }
        (out / "hy4-step-150.pt").write_text("fake optimizer at 150")
        self.tick(3600, step=150, tok_s=370, train_exit="0")
        self.deleted("completed")
        self.assertIn("hourly", (self.run_path / "watchdog.log").read_text())
        self.assertTrue(self.run.state()["final_sync_ok"])
        self.assertEqual(list(self.ocean.resources["volumes"]), ["foreign"])

        previous = self.run_path
        self.run_path = self.tmp / "continued"
        cfg = dict(self.cfg, stop_after=1200, resume_run=str(previous),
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
        self.tick(300, step=10, gpu=0)
        self.tick(600, step=11, gpu=42)
        self.tick(900, step=12, gpu=0)
        for interval in (1200, 1500, 1800):
            self.tick(interval, step=12, gpu=2)
        self.assertEqual(self.run.state()["phase"], "training")
        self.tick(2100, step=12, gpu=4)
        self.deleted("idle-gpu")

    def test_no_new_step(self):
        self.start()
        self.tick(300, step=10)
        self.tick(2099, step=10)
        self.assertEqual(self.run.state()["phase"], "training")
        self.tick(2100, step=10)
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
        with self.assertRaises(Failed):
            self.start()
        self.assertEqual(self.run.state()["stop"], "launch-failed")
        self.assertFalse(self.ocean.resources["droplets"])
        self.assertEqual(self.run.state()["phase"], "launching")
        self.tick(300)
        self.deleted("launch-failed")

    def test_deadman_silence_latches_delete_and_pc_cleans_up(self):
        workflow(self.run, ("launch",), KILL)
        host = self.node / "run/hy4-cloud"
        api = API(read_token(host / "kill-token"), self.base)
        (host / "pulse").write_text(str(EPOCH))
        self.assertFalse(deadman(host, EPOCH + 1799, api))
        self.assertTrue(deadman(host, EPOCH + 1800, api))
        (host / "pulse").write_text(str(EPOCH + 1801))
        self.assertTrue(deadman(host, EPOCH + 1801, api))
        self.run.teardown("host-deadman")
        self.deleted("host-deadman")

    def test_deadman_wall_deadline_even_with_recent_pulse(self):
        self.run.cfg["deadline_hours"] = 1
        workflow(self.run, ("launch",), KILL)
        host = self.node / "run/hy4-cloud"
        api = API(read_token(host / "kill-token"), self.base)
        (host / "pulse").write_text(str(EPOCH + 3599))
        self.assertTrue(deadman(host, EPOCH + 3600, api))
        self.assertFalse(self.ocean.resources["droplets"])
        self.run.teardown("host-deadman")
        self.deleted("host-deadman")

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
