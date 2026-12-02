#!/usr/bin/env python3
"""Local process shim for SSH and rsync. Never makes a network connection."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

node = Path(os.environ["HY4_FAKE_NODE"])
out = node / "scratch/loop-pilot/out"
argv = sys.argv[1:]
with (node / "subprocess.log").open("a") as f:
    f.write(json.dumps(argv) + "\n")
assert "HY4_DO_CONTROL_TOKEN" not in os.environ
assert "HY4_DO_KILL_TOKEN" not in os.environ


def path(value):
    return node / value.removeprefix("/")


def rsync():
    source, dest = argv[-2:]
    pull = ":/" in source
    if pull and (node / "fail-copy").exists():
        sys.exit(1)
    source = path(source.split(":", 1)[1]) if pull else Path(source)
    target = Path(dest) if pull else path(dest.split(":", 1)[1])
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.egg-info"))
    else:
        if dest.endswith("/"):
            target /= source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def ssh():
    action, *args = shlex.split(argv[-1])
    if action == "true":
        return
    if action == "findmnt":
        print("tmpfs")
        return
    if action == "install":
        for dest in args[3:]:
            path(dest).mkdir(parents=True, exist_ok=True)
    elif action == "sh":
        command = args[-1].split()
        if command[0] == "cd":  # Apply the same patch to the staged trainer.
            import subprocess

            repo = path(command[1])
            subprocess.run(["patch", "-p1", "--batch", "--forward"],
                           input=(repo / "cloud/trainer-stop-after.patch").read_bytes(),
                           cwd=repo, stdout=subprocess.DEVNULL, check=True)
        else:
            target = path(command[command.index(">") + 1].rstrip(";"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(sys.stdin.buffer.read())
    elif action == "cat":
        sys.stdout.buffer.write(path(args[0]).read_bytes())
    elif action == "systemctl":
        return
    else:
        assert action == "bash" and args[0] == "/run/hy4-cloud/remote.sh"
        remote(*args[1:])


def remote(action, *args):
    if action == "arm":
        run = path("/run/hy4-cloud")
        token = sys.stdin.buffer.read()
        assert token == (node / "issued-kill-token").read_bytes().strip()
        (run / "kill-token").write_bytes(token)
        (run / "kill-token").chmod(0o600)
        (run / "lease").write_text(json.dumps({"id": int(args[0]), "deadline": float(args[1])}))
        (run / "pulse").write_text("0")
    elif action == "mount":
        assert int(args[0]) >= 600_000_000_000
        out.mkdir(parents=True, exist_ok=True)
    elif action == "provision":
        assert path("/scratch/loop-pilot/data/shards/train-000.jsonl").is_file()
        (out / "provision.log").write_text("fake ROCm stack and weights ready\n")
    elif action == "preflight":
        (out / "fp8-preflight.log").write_text("fake FP8 test output\n")
        if (node / "fail-preflight").exists():
            sys.exit(1)
        if path("/scratch/loop-pilot/resume.pt").is_file():
            (out / "resume.step").write_text("150\n")
        else:
            (out / "hy4-step-10.pt").write_text("fake checkpoint at step 10\n")
    elif action == "train":
        (out / "train.log").write_text(f"fake detached training target {int(args[0])}\n")
    elif action == "status":
        if (node / "unreachable").exists():
            sys.exit(1)
        print((node / "telemetry.json").read_text())
    elif action == "export":
        checkpoints = list(out.glob("hy4-step-*.pt"))
        step = max((int(file.stem.split("-")[-1]) for file in checkpoints), default=10)
        if not checkpoints:
            return
        directory = out / f"adapter-{step}"
        directory.mkdir(exist_ok=True)
        checksums = []
        for name in ("ckpt_final.safetensors", "ckpt_final.json"):
            payload = f"fake adapter at step {step} {name}\n".encode()
            (directory / name).write_bytes(payload)
            checksums.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
        (directory / "SHA256SUMS").write_text("".join(checksums))
    else:
        sys.exit(2)


if Path(sys.argv[0]).name == "fake-rsync":
    rsync()
else:
    ssh()
