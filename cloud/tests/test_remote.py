"""Execute the shipped remote shell with local stand-ins for systemd and Docker."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest

from controller import HERE, digest


STUB = '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
with Path(os.environ["RECORD"]).open("a") as stream:
    stream.write(json.dumps([name, *args]) + "\\n")
if name == "findmnt":
    print("DOSCRATCH")
elif name == "df":
    print("Avail\\n1000000000000")
elif name == "flock":
    os.execv("/usr/bin/flock", ["flock", *args])
elif name == "docker":
    if args[:2] == ["image", "inspect"]:
        print("rocm/pytorch@sha256:stub")
    if "probe.py" in " ".join(args) and "checkpoint" in args:
        print(150)
    if "loop-trainer" in args:
        operation = args[args.index("loop-trainer") + 1]
        if operation == "train":
            assert args[args.index("--steps") + 1] == "1200"
            checkpoint = Path(args[args.index("--checkpoint") + 1])
            checkpoint.write_text("test optimizer")
            if "--resume" in args:
                assert args[args.index("--name") + 1] == "hy4-train"
        if operation == "export":
            if os.environ.get("FAIL_EXPORT"):
                sys.exit(1)
            archive = Path(args[args.index("--output") + 1])
            archive.write_text("test adapter")
            archive.with_suffix(".json").write_text("{}")
'''


class RemoteShell(unittest.TestCase):
    def test_preflight_train_export_and_stop(self):
        cache = HERE.parent / ".cache"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=cache) as directory:
            node = Path(directory)
            disk, host, binaries = (node / name for name in ("disk", "host", "bin"))
            binaries.mkdir()
            host.mkdir()
            record = node / "argv.log"
            shim = binaries / "stub"
            shim.write_text(STUB)
            shim.chmod(0o700)
            for command in ("docker", "systemctl", "systemd-run", "mountpoint",
                            "findmnt", "df", "rsync", "flock"):
                (binaries / command).symlink_to(shim)
            (host / "host.py").write_text("print('fake GPU telemetry')\n")
            script = node / "remote.sh"
            script.write_text((HERE / "remote.sh").read_text().replace(
                "/scratch", str(disk)).replace("/run/hy4-cloud", str(host)))
            env = {**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}", "RECORD": str(record)}

            def call(*args, fail_export=False):
                return subprocess.run(["bash", str(script), *args],
                                      env={**env, **({"FAIL_EXPORT": "1"} if fail_export else {})},
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)

            self.assertEqual(call("mount", "600000000000").returncode, 0)
            self.assertEqual(call("provision").returncode, 0)
            self.assertEqual(call("preflight", "150").returncode, 0)
            self.assertEqual(call("train", "150").returncode, 0)
            out = disk / "loop-pilot/out"
            with (out / ".export.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with subprocess.Popen(["bash", str(script), "train-job", "150"], env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as final:
                    try:
                        deadline = time.monotonic() + 3
                        while '"flock"' not in record.read_text() and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertIn('"flock"', record.read_text())
                        periodic = call("export")
                        result_while_locked = final.poll()
                    finally:
                        fcntl.flock(lock, fcntl.LOCK_UN)
                    self.assertNotEqual(periodic.returncode, 0)
                    self.assertIsNone(result_while_locked)
                    self.assertEqual(final.wait(timeout=10), 0)
            self.assertEqual(call("stop-train").returncode, 0)
            cp = out / "hy4-step-150.pt"
            self.assertEqual((out / "train.exit").read_text().strip(), "0")
            self.assertEqual(cp.with_suffix(".pt.sha256").read_text().strip(), digest(cp))
            self.assertTrue((out / "adapter-150/SHA256SUMS").is_file())
            self.assertFalse((out / "hy4.pt").exists())
            calls = [json.loads(line) for line in record.read_text().splitlines()]
            self.assertIn(["docker", "stop", "-t", "20", "hy4-train"], calls)
            self.assertEqual(call("train-job", "151", fail_export=True).returncode, 1)
            self.assertEqual((out / "train.exit").read_text().strip(), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
