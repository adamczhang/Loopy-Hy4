#!/usr/bin/env bash
# Populate a fresh Path A overlay from the Path A build and the verified upstream home.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: $0 <path-a-build-dir> <r3.1-overlay-home> <new-loop-overlay-home>" >&2
    exit 2
fi
built=$1/radiance_home
upstream=$2
home=$3
findmnt -M /run/media/adam-zhang/LAB >/dev/null
for f in "$built/architectures/hyv4flash.so" "$built/kernels/hy4loop.so" \
    "$upstream/kernels/libr4d_hy4flash.so" "$upstream/kernels/exl3i.so"; do
    [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }
done
mkdir -- "$home"
mkdir -- "$home"/{architectures,kernels}
cp -- "$built/architectures/hyv4flash.so" "$home/architectures/"
cp -- "$built/kernels/hy4loop.so" "$upstream/kernels/libr4d_hy4flash.so" \
    "$upstream/kernels/exl3i.so" "$home/kernels/"
