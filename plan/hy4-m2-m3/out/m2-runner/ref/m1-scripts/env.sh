# Shared variables for M1 (source me)
LAB=/run/media/adam-zhang/LAB
SERVE=/run/media/adam-zhang/SERVE
WT=$LAB/Projects/hy4-loop-adapter/.worktrees/m1
OUTD=$LAB/Projects/hy4-loop-adapter/plan/hy4-serve-g0/out/m1-runner
STOCK=$LAB/Projects/Radiance
BIN=$STOCK/build/bin
STOCK_HOME=$STOCK/build/radiance_home
MODEL=$SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad
G0=$WT/.cache/g0
TAG=exl3-2.4.1-r3.1
PKG=radiance-exl3-oot-$TAG-linux-x86_64-gfx1201
RELEASE=https://codeberg.org/keptn42/radiance-exl3-oot/releases/download/$TAG
OOT=$G0/pkg/$PKG
LOOP_HOME=$WT/.cache/loop-home
LOCK=$LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes/heavy.lock
PORT=18381
G0_HOME=$G0/home   # merged: stock symlinks + r3.1 files, no libr4d.so / libr4d_ricursive.so
export PATH=/opt/rocm/core-10.2/bin:$PATH ROCM_PATH=/opt/rocm/core-10.2
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
