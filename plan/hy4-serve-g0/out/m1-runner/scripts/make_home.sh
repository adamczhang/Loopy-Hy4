#!/usr/bin/env bash
# Merged G0 home like radiance-exl3-oot/home: stock entries symlinked, r3.1 overlay copied, stock libr4d.so left out.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -e "$G0_HOME" ] && { echo "exists: $G0_HOME"; exit 0; }
mkdir -p "$G0_HOME"
for e in "$STOCK_HOME"/*; do
  n=$(basename "$e")
  if [ -d "$e" ]; then mkdir "$G0_HOME/$n"; for f in "$e"/*; do ln -s "$f" "$G0_HOME/$n/"; done
  else ln -s "$e" "$G0_HOME/$n"; fi
done
rm -f "$G0_HOME/kernels/libr4d.so"
for d in architectures kernels quantizers; do
  for f in "$OOT/$d"/*; do rm -f "$G0_HOME/$d/$(basename "$f")"; cp "$f" "$G0_HOME/$d/"; done
done
rm -f "$G0_HOME/kernels/libr4d_ricursive.so"
ls "$G0_HOME/kernels"
