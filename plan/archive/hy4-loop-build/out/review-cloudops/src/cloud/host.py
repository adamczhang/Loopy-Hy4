"""Root-only Droplet heartbeat, self-delete and telemetry."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from transport import API, Failed, read_token

RUN = Path("/run/hy4-cloud")
OUT = Path("/scratch/loop-pilot/out")
METADATA = "http://169.254.169.254/metadata/v1/id"


def put(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def arm(run, droplet, deadline):
    with build_opener(ProxyHandler({})).open(METADATA, timeout=5) as response:
        if int(response.read()) != droplet:
            raise Failed("Droplet metadata ID did not match")
    token = sys.stdin.buffer.read(4096).strip()
    path = run / "kill-token"
    temporary = path.with_name(".kill-token")
    temporary.write_bytes(token)
    temporary.chmod(0o600)
    temporary.replace(path)
    api = API(read_token(path))
    if api.request("GET", f"/v2/droplets/{droplet}")["droplet"]["id"] != droplet:
        raise Failed("Kill token could not read own Droplet")
    now = time.time()
    put(run / "pulse", now)
    put(run / "lease", {"id": droplet, "deadline": deadline})


def deadman(run, now, api=None):
    lease = json.loads((run / "lease").read_text())
    pulse = json.loads((run / "pulse").read_text())
    if now < lease["deadline"] and now - pulse < 1800 and not (run / "expired").exists():
        return False
    put(run / "expired", True)
    api = api or API(read_token(run / "kill-token"))
    api.request("DELETE", f"/v2/droplets/{lease['id']}", absent=True)
    return True


def measured_steps(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            if not line.startswith('{"step":') or not line.endswith("\n"):
                continue
            result = json.loads(line)
            if (math.isfinite(result["loss"]) and result["tokens"] > 0
                    and math.isfinite(result["seconds"]) and result["seconds"] > 0):
                rows.append(result)
    return rows


def gpu_utilization():
    for sensor in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
        try:
            value = int(sensor.read_text())
        except (OSError, ValueError):
            continue
        if 0 <= value <= 100:
            return value
    return None


def status(run, out):
    if (run / "expired").exists():
        raise Failed("The Droplet lease has expired")
    put(run / "pulse", time.time())
    warmup = measured_steps(out / "warmup.log")
    train = measured_steps(out / "train.log")
    rows = train or warmup
    window = rows[-10:]
    latest = rows[-1] if rows else {}
    stage = (out / "train.exit")
    outcome = stage.read_text().strip() if stage.exists() else None
    if outcome is None and (out / "train.started").exists():
        unit = subprocess.run(["systemctl", "is-failed", "hy4-train.service"],
                              capture_output=True, text=True, timeout=5, check=False)
        if unit.stdout.strip() == "failed":
            outcome = "1"
    return {
        "step": latest.get("step", 0),
        "tok_s": latest.get("tokens_per_second"),
        "window_tok_s": (sum(row["tokens"] for row in window) /
                         sum(row["seconds"] for row in window)) if len(window) == 10 else None,
        "gpu": gpu_utilization() if (out / "gpu.phase").exists() else None,
        "train_exit": outcome,
    }


if __name__ == "__main__":
    os.umask(0o077)
    action, *arguments = sys.argv[1:]
    try:
        if action == "arm":
            arm(RUN, int(arguments[0]), float(arguments[1]))
        elif action == "deadman":
            deadman(RUN, time.time())
        elif action == "status":
            print(json.dumps(status(RUN, OUT), allow_nan=False))
        elif action == "gpu":
            utilization = gpu_utilization()
            if utilization is None:
                raise Failed("GPU utilization telemetry unavailable")
            print(f"Initial GPU utilization measurement: {utilization}%")
        else:
            sys.exit(2)
    except Exception:
        # A failed timer tick is retried by systemd. Never log token/input values.
        sys.exit("Hy4 host operation failed")
