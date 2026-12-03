# cloud-probe: Claude Code cloud VM ("Default" environment)

Read-only probe run 2026-12-03 22:08:15–22:08:22 UTC from a Loopy-Hy4 session. No secret values or env var values are included (variable names only).

## Summary

| Item | Value |
|---|---|
| OS release | Ubuntu 24.04.5 LTS (noble) |
| Kernel | 6.18.44-fc-v1252 x86_64 (Firecracker-style microVM kernel) |
| CPU model | Intel(R) Xeon(R) Processor (generic KVM model) |
| vCPUs | 4 (1 socket × 4 cores, 1 thread/core) |
| RAM | 15 GiB, no swap |
| Disk | / on /dev/vda: 252G fs, 8.8G used, **60G available** (per-session allowance); /tmp and $HOME on same fs |
| GPU | None (no nvidia-smi, no rocm-smi, no /dev/dri, no /dev/kfd) |
| Virtualization | KVM, full virt (lscpu); systemd-detect-virt reports `docker`; no cgroup cpu.max/memory.max limits visible |
| User | root (uid 0), HOME=/root, shell /bin/bash, repo at /home/user/Loopy-Hy4 |
| Python | 3.13.18 (pip 24.0, uv 0.11.32) |
| Node | v22.23.5 (npm 10.9.9) |
| GCC / Clang | gcc 13.3.0 / clang 18.1.3 |
| cmake / ninja | 3.28.3 / 1.11.1 |
| Others | go 1.24.7, rustc 1.97.0, git 2.43.0, gh 2.89.0, OpenJDK 21.0.13.1, ruby 3.3.6, psql 16.15, redis 7.0.15 |
| Docker | CLI 29.9.3 installed; **daemon not running** (no /var/run/docker.sock) |
| torch preinstalled | **No** (ModuleNotFoundError) |
| Shallow clone | **Yes** (51 commits visible, worktree 57M, .git 11M) |
| Uptime at probe | 0 min (fresh container) |
| Outbound HTTPS | via agent proxy (HTTPS_PROXY set, CA bundle /root/.ccr/ca-bundle.crt) |

## Network (curl -m 8, HTTP code)

| URL | Code |
|---|---|
| https://github.com | 400 (root via proxy; repo page and api.github.com return 200) |
| https://pypi.org/simple/ | 200 |
| https://files.pythonhosted.org | 404 (root path; host reachable) |
| https://registry.npmjs.org | 200 |
| https://huggingface.co | 200 |
| https://codeberg.org | 200 |
| https://download.pytorch.org/whl/cpu | 200 |
| https://repo.radeon.com | 200 |
| https://www.google.com | 200 |

## Raw outputs

```text
### $ date -u
Thu Dec  3 22:08:15 UTC 2026

### $ hostname; uname -a; cat /etc/os-release; cat /proc/version
vm
Linux vm 6.18.44-fc-v1252 #1 SMP PREEMPT_DYNAMIC @0 x86_64 x86_64 x86_64 GNU/Linux
PRETTY_NAME="Ubuntu 24.04.5 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.5 LTS (Noble Numbat)"
VERSION_CODENAME=noble
ID=ubuntu
ID_LIKE=debian
HOME_URL="https://www.ubuntu.com/"
SUPPORT_URL="https://help.ubuntu.com/"
BUG_REPORT_URL="https://bugs.launchpad.net/ubuntu/"
PRIVACY_POLICY_URL="https://www.ubuntu.com/legal/terms-and-policies/privacy-policy"
UBUNTU_CODENAME=noble
LOGO=ubuntu-logo
Linux version 6.18.44-fc-v1252 (builder@sandboxing) (gcc (GCC) 15.3.0, GNU ld (GNU Binutils) 2.46) #1 SMP PREEMPT_DYNAMIC @0

### $ nproc; lscpu | grep -E 'Model name|Socket|Core|Thread|MHz|Hypervisor|Virtualization|Flags' | cut -c1-200
4
Model name:                              Intel(R) Xeon(R) Processor
Thread(s) per core:                      1
Core(s) per socket:                      4
Socket(s):                               1
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm constant_tsc rep_good nopl
Hypervisor vendor:                       KVM
Virtualization type:                     full

### $ free -h; df -h / /tmp $HOME 2>/dev/null; lsblk 2>/dev/null | head
               total        used        free      shared  buff/cache   available
Mem:            15Gi       450Mi        15Gi        13Mi       319Mi        15Gi
Swap:             0B          0B          0B
Filesystem      Size  Used Avail Use% Mounted on
/dev/vda        252G  8.8G   60G  13% /
/dev/vda        252G  8.8G   60G  13% /
/dev/vda        252G  8.8G   60G  13% /
NAME  MAJ:MIN RM   SIZE RO TYPE MOUNTPOINTS
zram0 253:0    0     0B  0 disk 
vda   254:0    0   256G  0 disk /
vdb   254:16   0   9.6M  1 disk /opt/rclone
vdc   254:32   0 442.5M  1 disk /opt/claude-code
vdd   254:48   0  49.5M  1 disk /opt/env-runner
vde   254:64   0   772K  1 disk /mnt/skills/public
vdf   254:80   0   7.2M  1 disk /mnt/skills/examples

### $ nvidia-smi 2>&1 | head -5; rocm-smi 2>&1 | head -5; ls /dev/dri /dev/kfd 2>&1
bash: line 1: nvidia-smi: command not found
bash: line 1: rocm-smi: command not found
ls: cannot access '/dev/dri': No such file or directory
ls: cannot access '/dev/kfd': No such file or directory

### $ systemd-detect-virt 2>/dev/null; cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null; cat /proc/1/cgroup | head -3; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null
docker
9:name=systemd:/
8:pids:/
7:blkio:/

### $ ulimit -a | head -20; uptime; whoami; id; echo $SHELL; echo $HOME; pwd
real-time non-blocking time  (microseconds, -R) unlimited
core file size              (blocks, -c) 0
data seg size               (kbytes, -d) unlimited
scheduling priority                 (-e) 0
file size                   (blocks, -f) unlimited
pending signals                     (-i) 64276
max locked memory           (kbytes, -l) 8192
max memory size             (kbytes, -m) unlimited
open files                          (-n) 20000
pipe size                (512 bytes, -p) 8
POSIX message queues         (bytes, -q) 819200
real-time priority                  (-r) 0
stack size                  (kbytes, -s) 8192
cpu time                   (seconds, -t) unlimited
max user processes                  (-u) 64276
virtual memory              (kbytes, -v) unlimited
file locks                          (-x) unlimited
 22:08:15 up 0 min,  0 user,  load average: 0.00, 0.00, 0.00
root
uid=0(root) gid=0(root) groups=0(root)
/bin/bash
/root
/home/user/Loopy-Hy4

### $ for u in https://github.com https://pypi.org/simple/ https://files.pythonhosted.org https://registry.npmjs.org https://huggingface.co https://codeberg.org https://download.pytorch.org/whl/cpu https://repo.radeon.com https://www.google.com; do printf '%s ' $u; curl -sS -m 8 -o /dev/null -w '%{http_code}\n' $u 2>&1 | tail -1; done
https://github.com 400
https://pypi.org/simple/ 200
https://files.pythonhosted.org 404
https://registry.npmjs.org 200
https://huggingface.co 200
https://codeberg.org 200
https://download.pytorch.org/whl/cpu 200
https://repo.radeon.com 200
https://www.google.com 200

### $ python3 --version
Python 3.13.18

### $ pip --version
pip 24.0 from /usr/lib/python3/dist-packages/pip (python 3.13)

### $ uv --version
uv 0.11.32 (x86_64-unknown-linux-gnu)

### $ node --version
v22.23.5

### $ npm --version
10.9.9

### $ go version
go version go1.24.7 linux/amd64

### $ rustc --version
rustc 1.97.0 (2d8144b78 2026-07-07)

### $ gcc --version | head -1
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0

### $ clang --version | head -1
Ubuntu clang version 18.1.3 (1ubuntu1)

### $ cmake --version | head -1
cmake version 3.28.3

### $ ninja --version
1.11.1

### $ git --version
git version 2.43.0

### $ gh --version | head -1
gh version 2.89.0 (2026-03-26)

### $ docker --version
Docker version 29.9.3, build 5457199

### $ docker info 2>&1 | head -3
Client: Docker Engine - Community
 Version:    29.9.3
 Context:    default

### $ java -version 2>&1 | head -1
(JAVA_TOOL_OPTIONS proxy/truststore banner omitted)
openjdk version "21.0.13.1" 2026-11-17

### $ ruby --version
ruby 3.3.6 (2024-11-05 revision 75015d4c1f) [x86_64-linux]

### $ psql --version
psql (PostgreSQL) 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1)

### $ redis-server --version
Redis server v=7.0.15 sha=00000000:0 malloc=jemalloc-5.3.0 bits=64 build=d064f9f48c901a92

### $ python3 -c "import torch" 2>&1 | tail -1; echo exit=$?
ModuleNotFoundError: No module named 'torch'
exit=0

### $ env | grep -iE '^(CLAUDE|ANTHROPIC|CCR|CODE|SESSION|HTTP|HTTPS|NO)_?PROXY|^(CLAUDE|ANTHROPIC|CCR)' | sed 's/=.*/=<set>/'
CLAUDE_CODE_REQUIRED_PLUGINS_HOLD=<set>
CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD=<set>
CLAUDE_CODE_ARTIFACT_MULTI_FILE=<set>
CLAUDE_CODE_ACCOUNT_UUID=<set>
CLAUDE_CODE_CHILD_SESSION=<set>
CCR_AGENT_PROXY_ENABLED=<set>
no_proxy=<set>
CLAUDE_CODE_USER_EMAIL=<set>
CLAUDE_CODE_SESSION_ID=<set>
CLAUDE_CODE_DEBUG=<set>
CCR_ASYNC_FIRST_HEARTBEAT=<set>
CLAUDE_CODE_CCR_EVENT_FLUSH_POLICY=<set>
CLAUDE_CODE_REMOTE_SDK_URL=<set>
CLAUDE_PID=<set>
CLAUDE_AUTO_BACKGROUND_TASKS=<set>
CLAUDE_CODE_BG_TASKS_REPORT_RUNNING=<set>
CLAUDE_AFTER_LAST_COMPACT=<set>
CLAUDE_CODE_ARTIFACT_TYPE_CATALOG=<set>
CLAUDE_EFFORT=<set>
CCR_DIAG_FLUSH_INTERVAL_S=<set>
CLAUDE_CODE_GZIP_REQUEST_BODIES=<set>
CLAUDE_CODE_ARTIFACT_ASSETS=<set>
CCR_OTLP_METRICS_INTERVAL_S=<set>
CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST=<set>
CLAUDE_CODE_ARTIFACT_TYPE_CLOUD_CREATE=<set>
CLAUDE_CODE_MESSAGING_SOCKET=<set>
CLAUDE_CODE_CONTAINER_ID=<set>
CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=<set>
CLAUDE_CODE_ARTIFACT_DB=<set>
CCR_UPSTREAM_PROXY_ENABLED=<set>
CLAUDE_CODE_ARTIFACT_TYPES=<set>
CLAUDECODE=<set>
CLAUDE_CODE_REMOTE_ENVIRONMENT_TYPE=<set>
CLAUDE_CODE_JIT_POLICY_AFTER_STARTUP=<set>
CCR_ENABLE_TRACING=<set>
CLAUDE_CODE_CHILD_NOTES_DIR=<set>
CLAUDE_CODE_WORKER_EPOCH=<set>
CLAUDE_CODE_SESSION_ATTENDED=<set>
CLAUDE_CODE_CHROME_SIDE_PANEL=<set>
CLAUDE_CODE_REMOTE_SESSION_ID=<set>
CLAUDE_CODE_PROXY_RESOLVES_HOSTS=<set>
CLAUDE_CODE_CONFIG_WATCH_EVENTS=<set>
https_proxy=<set>
CLAUDE_CODE_DISABLE_TERMINAL_TITLE=<set>
CCR_SESSION_PROFILE=<set>
ANTHROPIC_BASE_URL=<set>
CLAUDE_CODE_DIAGNOSTICS_FILE=<set>
CLAUDE_ENABLE_STREAM_WATCHDOG=<set>
CCR_SETUP_SCRIPT_FAILURE_CONTINUES=<set>
CLAUDE_CODE_REMOTE_HERMETIC_MODE=<set>
CLAUDE_CODE_DISABLE_ARTIFACT=<set>
CLAUDE_CODE_ENVIRONMENT_RUNNER_VERSION=<set>
CLAUDE_CODE_MCP_NO_REDIAL_AFTER_POLICY_REFUSAL=<set>
CLAUDE_CODE_DISABLE_BUILTIN_ANTMCP=<set>
CLAUDE_ADDITIONAL_DIRECTORIES=<set>
CCR_AGENT_PROXY_CA_WATCH_ENABLED=<set>
NO_PROXY=<set>
CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH=<set>
CLAUDE_CODE_USE_CCR_V2=<set>
CLAUDE_CODE_SYNC_SESSION_REFS=<set>
HTTPS_PROXY=<set>
CCR_AUTO_MODE_ENVIRONMENT=<set>
CCR_AUTO_MODE_USER_ENV_KEYS_FACT=<set>
CLAUDE_CODE_PARKED_STOP_RETIRES=<set>
CCR_SPAWN_TIMESTAMP_MS=<set>
CCR_ASYNC_REGISTER_WORKER=<set>
CCR_EGRESS_GATEWAY_ENABLED=<set>
CLAUDE_CODE_TEE_SDK_STDOUT=<set>
CLAUDE_CODE_ENTRYPOINT=<set>
CLAUDE_CODE_MCP_ALWAYS_LOAD_JOIN_BEFORE_INPUT=<set>
CLAUDE_CODE_HOSTED_DESKTOP=<set>
CCR_PRELOAD_CLAUDE=<set>
CLAUDE_CODE_VERSION=<set>
CLAUDE_CODE_ELEGANT_MEADOW=<set>
CLAUDE_CODE_EXECPATH=<set>
CLAUDE_CODE_REMOTE_SEND_KEEPALIVES=<set>
CLAUDE_CODE_INCLUDE_PARTIAL_MESSAGES=<set>
CLAUDE_CODE_REMOTE=<set>
CLAUDE_CODE_POST_FOR_SESSION_INGRESS_V2=<set>
CLAUDE_CODE_ORGANIZATION_UUID=<set>
CLAUDE_CODE_SYNC_PLUGINS=<set>
CLAUDE_SESSION_INGRESS_TOKEN_FILE=<set>
CLAUDE_CODE_SYNC_SKILLS=<set>
CLAUDE_CODE_HOLD_UNANSWERED_PARKED_PERMISSION=<set>
CLAUDE_CODE_MESSAGING_TOKEN=<set>

### $ git remote -v | head -1; git branch -a | head; git log -1 --oneline; git rev-parse --is-shallow-repository; git rev-list --count HEAD; du -sh .; du -sh .git
origin	https://github.com/adamczhang/Loopy-Hy4 (fetch)
* claude/dreamy-mccarthy-8bi5h5
  main
  remotes/origin/claude/dreamy-mccarthy-8bi5h5
  remotes/origin/main
4136c2b plan: expert layout A/B result; GPUs idle before restart
true
51
57M	.
11M	.git

### $ date -u
Thu Dec  3 22:08:22 UTC 2026


### $ docker info 2>&1 | sed -n "/^Server/,+3p"   (follow-up)
Server:
failed to connect to the docker API at unix:///var/run/docker.sock; ... connect: no such file or directory

### follow-up: curl https://github.com/adamczhang/Loopy-Hy4 -> 200 ; curl https://api.github.com -> 200
```
