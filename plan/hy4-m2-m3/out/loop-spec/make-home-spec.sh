#!/usr/bin/env bash
# hy4-loop/spec: keptn/.home-spec = keptn/.home (stock entries symlinked, OOT plugins copied, hy4loop.so)
# with the hy4-loop/spec build's hyv4flash.so. libr4d_hy4flash.so, exl3i.so and hy4loop.so are the
# Gate 1 files (the spec branch changes only hyv4flash.cpp and tests). Run after the spec build.
set -euo pipefail
K=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn
SO=$K/.worktrees/spec/build-spec/radiance_home/architectures/hyv4flash.so
findmnt -M /run/media/adam-zhang/LAB >/dev/null
for f in "$SO" "$K/.home/architectures/hyv4flash.so" "$K/.home/kernels/hy4loop.so"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
rm -rf -- "$K/.home-spec"
cp -a "$K/.home" "$K/.home-spec"
cp "$SO" "$K/.home-spec/architectures/hyv4flash.so"
(cd "$K/.home-spec" && sha256sum architectures/hyv4flash.so kernels/libr4d_hy4flash.so kernels/exl3i.so kernels/hy4loop.so | cut -c1-16,65-)
