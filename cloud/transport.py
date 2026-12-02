"""Credential-safe DigitalOcean and OpenSSH transports."""
import ctypes
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import resource
import shlex
import stat
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

DO = "https://api.digitalocean.com"
TOKEN_NAMES = ("HY4_DO_CONTROL_TOKEN", "HY4_DO_KILL_TOKEN")


class Failed(RuntimeError):
    pass


def protect_process():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # Linux PR_SET_DUMPABLE
        raise Failed("Could not disable process dumps")


def read_token(path, env=None):
    if path:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise Failed("Token files must be regular files with mode 0600")
            if info.st_uid != os.getuid():
                raise Failed("Token file must belong to the invoking user")
            token = stream.read(4096).strip()
    else:
        token = os.environ.get(env, "").encode()
    if not re.fullmatch(rb"[A-Za-z0-9_.~-]{16,256}", token):
        raise Failed("Missing or malformed runtime token")
    return token


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class API:
    def __init__(self, token, base=DO):
        self.base = base
        self.token = token
        self.positive_clock_offset = 0
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, method, path, body=None, absent=False, timeout=12):
        if not path.startswith("/v2/"):
            raise Failed("Unexpected DigitalOcean API path")
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.base + path, data=data, method=method, headers={
            "Authorization": "Bearer " + self.token.decode(),
            "Content-Type": "application/json",
        })
        try:
            with self.opener.open(request, timeout=timeout) as response:
                date = response.headers.get("Date")
                if date:
                    try:
                        self.positive_clock_offset = max(
                            0, parsedate_to_datetime(date).timestamp() - time.time()
                        )
                    except (ValueError, OverflowError):
                        pass
                raw = response.read()
                return json.loads(raw) if raw else None
        except HTTPError as error:
            error.close()
            if absent and error.code == 404:
                return None
            raise Failed(f"DigitalOcean {method} returned HTTP {error.code}") from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise Failed(f"DigitalOcean {method} transport or response failed") from None

    def list(self, path, key):
        path += ("&" if "?" in path else "?") + "per_page=200"
        seen = set()
        while path:
            if path in seen:
                raise Failed("DigitalOcean API pagination loop")
            seen.add(path)
            page = self.request("GET", path)
            yield from page[key]
            url = page.get("links", {}).get("pages", {}).get("next")
            path = None
            if url:
                next_page = urlsplit(url)
                if next_page.netloc and next_page.netloc != urlsplit(self.base).netloc:
                    raise Failed("Unexpected DigitalOcean pagination origin")
                path = next_page.path + "?" + next_page.query


def command(argv, *, data=None, timeout=30, allow_failure=False):
    env = {key: value for key, value in os.environ.items() if key not in TOKEN_NAMES}
    try:
        result = subprocess.run(argv, input=data if data is not None else b"",
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired):
        raise Failed(f"{Path(argv[0]).name} could not run or timed out") from None
    if result.returncode and not allow_failure:
        raise Failed(f"{Path(argv[0]).name} exited {result.returncode}")
    return result.stdout


class SSH:
    def __init__(self, root, ip, ssh="ssh", rsync="rsync"):
        self.target = f"root@{ip}"
        self.ssh = [
            ssh, "-F", "/dev/null", "-i", str(root / "identity"), "-o", "IdentitiesOnly=yes",
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={root / 'known_hosts'}",
            "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
            "-o", "ForwardAgent=no",
        ]
        self.rsync = rsync

    def call(self, *argv, data=None, timeout=25):
        return command([*self.ssh, self.target, shlex.join(map(str, argv))],
                       data=data, timeout=timeout)

    def copy(self, source, dest, *, pull=False, timeout=300):
        options = ["-rt", "--checksum", "--timeout=30", "--protect-args",
                   "--no-links", "--exclude=__pycache__/", "--exclude=*.egg-info/",
                   "--exclude=.venv/", "--exclude=.cache/", "--exclude=.git/",
                   "--exclude=tmp*/", "--exclude=*.tmp", "--exclude=hy4.pt"]
        if pull:
            source = f"{self.target}:{source}"
        else:
            dest = f"{self.target}:{dest}"
        command([self.rsync, *options, "-e", shlex.join(self.ssh), "--", source, dest],
                timeout=timeout)
