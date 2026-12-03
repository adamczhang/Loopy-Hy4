#!/usr/bin/env bash
# verify_oot.sh -- verify full and per-plugin standalone OOT builds against an installed
# Radiance ABI 46 SDK prefix, run all host tests, and verify plugin loading with rad-info.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <radiance-sdk-prefix> <build-root> [extra-cmake-args...]" >&2
  exit 2
fi

PREFIX="$1"
WORK="$2"
shift 2
EXTRA_ARGS=("$@")
SRC="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${JOBS:-}" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 12 ]; then JOBS=12; fi
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: JOBS must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

EXPECT_HIP=1
for arg in "${EXTRA_ARGS[@]}"; do
  case "$arg" in
    -DEXL3_BUILD_HIP=OFF|-DEXL3_BUILD_HIP=0|-DEXL3_BUILD_HIP=FALSE|-DEXL3_BUILD_HIP=NO)
      EXPECT_HIP=0 ;;
  esac
done

mkdir -p "$WORK"
FULL_B="$WORK/full"
HOME_OUT="$WORK/home"
rm -rf "$FULL_B" "$HOME_OUT"
mkdir -p "$HOME_OUT"/{kernels,architectures,quantizers}

echo "=== 1. Full OOT monorepo configure & build ==="
cmake -S "$SRC" -B "$FULL_B" -G Ninja \
  -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$WORK/install" \
  -DRAD_PLUGIN_INSTALL_HOME="$HOME_OUT" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  "${EXTRA_ARGS[@]}"
cmake --build "$FULL_B" -j"$JOBS"

echo "=== 2. Host unit and claim tests ==="
ctest --test-dir "$FULL_B" -L host --output-on-failure -j"$JOBS"

echo "=== 3. Install plugins into clean overlay RADIANCE_HOME ==="
cmake --install "$FULL_B"
for rel in \
  quantizers/exl3quant.so \
  architectures/qwen35_exl3.so \
  architectures/qwen35moe_exl3.so \
  architectures/gemma4_exl3.so \
  architectures/bailing_exl3.so \
  architectures/nemotronh_exl3.so \
  architectures/hyv4flash.so \
  architectures/ricursive_exl3.so; do
  if [ ! -f "$HOME_OUT/$rel" ]; then
    echo "ERROR: expected installed plugin missing: $HOME_OUT/$rel" >&2
    exit 1
  fi
done
if [ "$EXPECT_HIP" -eq 1 ]; then
  for rel in kernels/exl3i.so kernels/libr4d_hy4flash.so kernels/libr4d_ricursive.so; do
    if [ ! -f "$HOME_OUT/$rel" ]; then
      echo "ERROR: expected HIP kernel plugin missing: $HOME_OUT/$rel" >&2
      exit 1
    fi
  done
else
  for rel in kernels/exl3i.so kernels/libr4d_hy4flash.so kernels/libr4d_ricursive.so; do
    if [ -f "$FULL_B/radiance_home/$rel" ] && [ ! -f "$HOME_OUT/$rel" ]; then
      echo "ERROR: $rel was built but missing from $HOME_OUT/$rel" >&2
      exit 1
    fi
  done
fi
STOCK_KERNELS="${RADIANCE_STOCK_KERNELS:-$PREFIX/share/radiance/kernels}"

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "=== 4a. Verify combined overlay RADIANCE_HOME=<oot>:<stock> with rad-info ==="
  RADIANCE_HOME="$HOME_OUT:$PREFIX/share/radiance" "$PREFIX/bin/rad-info" --plugins
fi

cp -a "$PREFIX/share/radiance/kernels/libref.so" "$HOME_OUT/kernels/" 2>/dev/null || true
cp -a "$PREFIX/share/radiance/quantizers/libquant.so" "$HOME_OUT/quantizers/" 2>/dev/null || true

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "=== 4b. Verify standalone RADIANCE_HOME with rad-info ==="
  RADIANCE_HOME="$HOME_OUT" "$PREFIX/bin/rad-info" --plugins
fi

if [ -x "$PREFIX/bin/rad-schemas" ] && [ -f "$HOME_OUT/kernels/exl3i.so" ]; then
  echo "=== 5. Verify schema registration and compatibility with rad-schemas ==="
  "$PREFIX/bin/rad-schemas" "$HOME_OUT/kernels/exl3i.so" > "$WORK/schemas.txt"
  grep -E 'exl3i_|moe_exl3_|embed_exl3i|embed_tq' "$WORK/schemas.txt" > "$WORK/exl3_schemas.txt" || true
  if [ ! -s "$WORK/exl3_schemas.txt" ]; then
    echo "ERROR: no EXL3 schemas registered by rad-schemas" >&2
    exit 1
  fi
  head -n 30 "$WORK/exl3_schemas.txt"
  SCHEMA_LIBS=("$HOME_OUT/kernels/exl3i.so")
  if [ -f "$HOME_OUT/kernels/libr4d_hy4flash.so" ]; then
    SCHEMA_LIBS+=("$HOME_OUT/kernels/libr4d_hy4flash.so")
  fi
  if [ -f "$HOME_OUT/kernels/libr4d_ricursive.so" ]; then
    SCHEMA_LIBS+=("$HOME_OUT/kernels/libr4d_ricursive.so")
  fi
  if [ -d "$STOCK_KERNELS" ]; then
    for stock_so in "$STOCK_KERNELS"/*.so; do
      [ -f "$stock_so" ] || continue
      base="$(basename "$stock_so")"
      if [ "$base" = "exl3i.so" ]; then
        continue
      fi
      SCHEMA_LIBS+=("$stock_so")
    done
  fi
  if [ "${#SCHEMA_LIBS[@]}" -gt 1 ]; then
    echo "--- rad-schemas compatibility diff against stock kernels ---"
    "$PREFIX/bin/rad-schemas" "${SCHEMA_LIBS[@]}"
  fi
fi

if [ "$EXPECT_HIP" -eq 1 ] && [ -f "$FULL_B/compile_commands.json" ]; then
  echo "=== 5b. Verify OOT chained scalar-load ISA audit ==="
  J="$JOBS" python3 -B "$SRC/tools/chain_scalar_audit_oot.py" "$FULL_B" "$WORK/chain-audit" --check
fi
if command -v python3 >/dev/null 2>&1; then
  echo "=== 5c. Smoke-check exl3_recipe_check.py ==="
  python3 -B -m py_compile "$SRC/tools/exl3_recipe_check.py"
fi

echo "=== 6. Per-plugin isolated configure & build checks ==="
for p in KERNELS QUANT QWEN35 GEMMA4 BAILING NEMOTRONH HY4 RICURSIVE; do
  PB="$WORK/only-$p"
  rm -rf "$PB"
  cmake -S "$SRC" -B "$PB" -G Ninja \
    -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DRAD_PLUGIN_INSTALL_HOME="$WORK/home-$p" \
    -DEXL3_BUILD_KERNELS=OFF \
    -DEXL3_BUILD_QUANT=OFF \
    -DEXL3_BUILD_QWEN35=OFF \
    -DEXL3_BUILD_GEMMA4=OFF \
    -DEXL3_BUILD_BAILING=OFF \
    -DEXL3_BUILD_NEMOTRONH=OFF \
    -DEXL3_BUILD_HY4=OFF \
    -DEXL3_BUILD_RICURSIVE=OFF \
    "-DEXL3_BUILD_${p}=ON" \
    "${EXTRA_ARGS[@]}"
  cmake --build "$PB" -j"$JOBS"
  ctest --test-dir "$PB" -L host --output-on-failure -j"$JOBS"
  rm -rf "$PB" "$WORK/home-$p"
done

echo "=== ALL OOT CHECKS PASSED ==="
