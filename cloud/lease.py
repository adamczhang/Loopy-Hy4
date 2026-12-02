"""Build the early-boot lease installer sent only in the Droplet create body."""
from pathlib import Path
import shlex

HERE = Path(__file__).resolve().parent


def boothook(token, started, deadline, runtime="/run/hy4-cloud",
             units="/run/systemd/system", durable="/var/lib/hy4-cloud"):
    lines = ["#cloud-boothook", "#!/bin/sh", "set -eu", "umask 077",
             'test "$(findmnt -n -o FSTYPE --target /run)" = tmpfs',
             f"install -d -m 0700 {shlex.quote(runtime)} {shlex.quote(durable)}"]

    def write(path, text):
        assert "\nHY4_EOF\n" not in text
        lines.extend([f"cat > {shlex.quote(path)} <<'HY4_EOF'", text.rstrip("\n"), "HY4_EOF"])

    for file in ("host.py", "transport.py", "remote.sh"):
        write(f"{runtime}/{file}", (HERE / file).read_text())
    write(f"{runtime}/kill-token", token.decode())
    for file in ("hy4-deadman.service", "hy4-deadman.timer"):
        write(f"{units}/{file}", (HERE / file).read_text())
    lines.extend([
        "/usr/bin/python3 " + shlex.join([
            f"{runtime}/host.py", "boot", str(started), str(deadline), runtime, durable,
        ]),
        "systemctl daemon-reload",
        "systemctl start --no-block hy4-deadman.timer",
    ])
    payload = "\n".join(lines) + "\n"
    if len(payload.encode()) > 65536:
        raise ValueError("Cloud-init payload exceeds DigitalOcean's user-data limit")
    return payload
