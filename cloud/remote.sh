#!/usr/bin/env bash
set -euo pipefail
umask 077

pilot=/scratch/loop-pilot
out=$pilot/out
repo=$pilot/repo
cfg=trainer/configs/hy4-flash-fp8-mi300x.json
weights=$pilot/weights/hy4-flash-fp8
data=$pilot/data/shards
anchors=$pilot/anchors
image=rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1

inside() {
    local runtime
    runtime=$(cat "$out/runtime-image.txt")
    docker run --rm --entrypoint /usr/bin/env --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
      --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
      -v /scratch:/scratch -w "$repo" \
      -e HF_HOME="$pilot/hf-cache" -e TRITON_CACHE_DIR="$pilot/triton-cache" \
      -e PIP_CACHE_DIR="$pilot/pip-cache" -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
      -e PATH="$pilot/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
      "$runtime" "$@"
}

trainer() {
    inside env HF_HUB_OFFLINE=1 loop-trainer "$@"
}

inputs=(--config "$cfg" --data "$data")
train_args=("${inputs[@]}" --cache-dir "$anchors" --steps 1200
            --checkpoint-every 25 --min-tokens-per-second 200)

case "${1:?remote action required}" in
arm)
    python3 /run/hy4-cloud/host.py arm "$2" "$3"
    systemctl daemon-reload
    systemctl start hy4-deadman.timer
    systemctl is-active --quiet hy4-deadman.timer
    ;;
mount)
    install -d -m 0700 /scratch
    if ! mountpoint -q /scratch; then
        mount -L DOSCRATCH /scratch
    fi
    test "$(findmnt -n -o LABEL --mountpoint /scratch)" = DOSCRATCH
    free_bytes=$(df -B1 --output=avail /scratch | tail -1)
    (( free_bytes >= $2 ))
    awk '/^MemTotal:/ { exit !($2 >= 32 * 1024 * 1024) }' /proc/meminfo
    install -d -m 0700 "$out" "$repo" "$data"
    # The GPU image provides the host driver. Docker is needed on the host.
    if ! command -v docker >/dev/null || ! command -v rsync >/dev/null; then
        apt-get -q update
        DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 -qy install docker.io rsync
    fi
    systemctl start docker
    ;;
provision)
    exec > "$out/provision.log" 2>&1
    docker pull "$image"
    docker image inspect --format '{{index .RepoDigests 0}}' "$image" > "$out/runtime-image.txt"
    inside python -m venv --system-site-packages "$pilot/.venv"
    inside python -m pip install 'transformers==4.57.6' 'safetensors==0.8.0' 'pytest>=8'
    inside python -m pip install --no-deps -e trainer
    inside hf download tencent/Hy4-flash-FP8 --local-dir "$weights" \
      --revision 8ae0de2741c06143d5f6132f980c52cc46abf287
    inside python "$repo/cloud/probe.py" weights "$weights"
    inside python -m pytest trainer/tests > "$out/tests.log" 2>&1
    inside python "$repo/cloud/probe.py" fp8 > "$out/fp8-preflight.log" 2>&1
    python3 /run/hy4-cloud/host.py gpu >> "$out/fp8-preflight.log"
    touch "$out/gpu.phase"
    trainer cache "${inputs[@]}" --cache-dir "$anchors" > "$out/cache.log" 2>&1
    ;;
preflight)
    trainer check-hy4-reference "${inputs[@]}" > "$out/pr-t1-parity.log" 2>&1
    from=0
    resume=()
    if [[ -f "$pilot/resume.pt" ]]; then
        from=$(inside python "$repo/cloud/probe.py" checkpoint "$pilot/resume.pt")
        (( from > 0 && from < $2 ))
        printf '%s\n' "$from" > "$out/resume.step"
        resume=(--resume "$pilot/resume.pt")
    fi
    stop=$(( from + 10 < $2 ? from + 10 : $2 ))
    # Use the normal checkpoint basename so any crossed 25-step boundary is durable.
    trainer train "${train_args[@]}" "${resume[@]}" --stop-after "$stop" --checkpoint "$out/hy4.pt" \
      > "$out/warmup.log" 2>&1
    mv "$out/hy4.pt" "$out/hy4-step-$stop.pt"
    printf '%s\n' "$stop" > "$out/warmup.step"
    ;;
train)
    systemd-run --quiet --unit=hy4-train.service --property=Type=exec --property=TimeoutStopSec=30 \
        --property=RequiresMountsFor="$pilot" /bin/bash "$0" train-job "$2"
    ;;
train-job)
    trap 'result=$?; printf "%s\n" "$result" > "$out/train.exit.tmp"; mv "$out/train.exit.tmp" "$out/train.exit"' EXIT
    touch "$out/train.started"
    from=$(cat "$out/warmup.step")
    if (( from == $2 )); then
        exit 0
    fi
    resume="$out/hy4-step-$from.pt"
    trainer train "${train_args[@]}" --stop-after "$2" --resume "$resume" \
      --checkpoint "$out/hy4.pt" > "$out/train.log" 2>&1
    mv "$out/hy4.pt" "$out/hy4-step-$2.pt"
    ;;
export)
    exec 9>"$out/.export.lock"
    flock -w 5 9
    shopt -s nullglob
    checkpoint=
    step=0
    if [[ -f "$pilot/resume.pt" && -s "$out/resume.step" ]]; then
        checkpoint="$pilot/resume.pt"
        step=$(cat "$out/resume.step")
    fi
    for path in "$out"/hy4-step-*.pt; do
        name=${path##*/}
        number=${name#hy4-step-}
        number=${number%.pt}
        [[ "$number" =~ ^[0-9]+$ ]] || continue
        if (( number > step )); then
            checkpoint=$path
            step=$number
        fi
    done
    [[ -n "$checkpoint" && ! -d "$out/adapter-$step" ]] || exit 0
    staging=$(mktemp -d "$out/tmp.XXXXXX")
    trap 'rm -rf "$staging"' EXIT
    trainer export --checkpoint "$checkpoint" --output "$staging/ckpt_final.safetensors" \
        > "$out/export.log" 2>&1
    (cd "$staging"; sha256sum ckpt_final.safetensors ckpt_final.json > SHA256SUMS)
    mv "$staging" "$out/adapter-$step"
    ;;
status)
    exec python3 /run/hy4-cloud/host.py status
    ;;
*)
    exit 2
    ;;
esac
