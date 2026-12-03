#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
findmnt -M "$LAB" >/dev/null; findmnt -M "$SERVE" >/dev/null
mkdir -p "$G0"/{dl,pkg,runs}
git -C "$STOCK" describe --tags --always --dirty
test -x "$BIN/radiance"; test -r "$MODEL"
( cd "$G0/dl"
  [ -f "$PKG.tar.gz" ] || curl --fail --show-error --location --max-filesize 100000000 -O "$RELEASE/$PKG.tar.gz"
  [ -f "$PKG.tar.gz.sha256" ] || curl --fail --show-error --location -O "$RELEASE/$PKG.tar.gz.sha256"
  sha256sum -c "$PKG.tar.gz.sha256"; stat -c '%s bytes' "$PKG.tar.gz" )
[ -d "$OOT" ] || tar -xzf "$G0/dl/$PKG.tar.gz" -C "$G0/pkg"
test -f "$OOT/architectures/hyv4flash.so"; test -f "$OOT/kernels/libr4d_hy4flash.so"; test -f "$OOT/kernels/exl3i.so"
"$BIN/rad-info" --plugins --home "$OOT:$STOCK_HOME" > "$G0/plugins.log" 2>&1
grep -F hyv4flash "$G0/plugins.log"
"$BIN/rad-schemas" "$OOT/kernels/exl3i.so" "$OOT/kernels/libr4d_hy4flash.so" "$STOCK_HOME"/kernels/*.so > "$G0/schemas.log" 2>&1 || echo "rad-schemas exit $?"
grep -E 'router_sigmoid_topk_scatter|rmsnorm_had_quant_i8g' "$G0/schemas.log" | head
grep -ciE 'disagree|mismatch|conflict' "$G0/schemas.log" || true
cp "$G0/plugins.log" "$G0/schemas.log" "$OUTD/"
