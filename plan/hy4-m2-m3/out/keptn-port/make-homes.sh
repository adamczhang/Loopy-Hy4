#!/usr/bin/env bash
# hy4-loop: two merged RADIANCE_HOMEs for stock Radiance v2.4.1, as m1-runner's make_home.sh built the
# r3.1 G0 home: stock entries symlinked, stock libr4d.so left out, OOT plugins copied over them,
# libr4d_ricursive.so left out.
#   keptn/.home        the ported plugin (build-hy4loop) plus hy4loop.so
#   keptn/.home-stock  the same files with the pristine exl3-2.4.1-r3.2 hyv4flash.so, no hy4loop.so
# Run after the build (and build-stock) under the heavy lock. Re-running replaces both homes.
set -euo pipefail
K=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/keptn
STOCK_HOME=/run/media/adam-zhang/LAB/Projects/Radiance/build/radiance_home
findmnt -M /run/media/adam-zhang/LAB >/dev/null
OOT=$K/build-hy4loop/radiance_home
PRISTINE=$K/build-stock/radiance_home/architectures/hyv4flash.so
for f in "$OOT/architectures/hyv4flash.so" "$OOT/kernels/libr4d_hy4flash.so" "$OOT/kernels/exl3i.so" \
         "$OOT/kernels/hy4loop.so" "$PRISTINE"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
merged() {
  local home=$1
  rm -rf -- "$home"; mkdir -p -- "$home"
  for e in "$STOCK_HOME"/*; do
    n=$(basename "$e")
    if [ -d "$e" ]; then mkdir "$home/$n"; for f in "$e"/*; do ln -s "$f" "$home/$n/"; done
    else ln -s "$e" "$home/$n"; fi
  done
  rm -f "$home/kernels/libr4d.so"
  for d in architectures kernels quantizers; do
    [ -d "$OOT/$d" ] || continue
    mkdir -p "$home/$d"
    for f in "$OOT/$d"/*.so; do rm -f "$home/$d/$(basename "$f")"; cp "$f" "$home/$d/"; done
  done
  rm -f "$home/kernels/libr4d_ricursive.so"
}
merged "$K/.home"
merged "$K/.home-stock"
rm -f "$K/.home-stock/kernels/hy4loop.so"
cp "$PRISTINE" "$K/.home-stock/architectures/hyv4flash.so"
for h in "$K/.home" "$K/.home-stock"; do
  echo "$h"; (cd "$h" && sha256sum architectures/hyv4flash.so kernels/libr4d_hy4flash.so kernels/exl3i.so kernels/hy4loop.so 2>/dev/null | cut -c1-16,65- || true)
done
