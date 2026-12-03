#!/usr/bin/env bash
# build_engine.sh SRC BUILD LOGPREFIX — Code000-style Release build, ROCm 10.1, g++-14, own ccache dir. Run under the lock.
set -uo pipefail
SRC=$1; B=$2; LP=$3; R=/opt/rocm/core-10.1
export PATH=$R/bin:$PATH ROCM_PATH=$R CCACHE_DIR=/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.cache/ccache
L=/run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/plan/hy4-issues-30-74/out/lanes
echo "m1-runner (hy4-loop-adapter) engine build $(basename $SRC) $(date -Iseconds)" > $L/heavy.holder
trap 'echo "m1-runner released $(date -Iseconds)" > $L/heavy.holder' EXIT
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = nvme ] && printf '%s %s°C; ' "$(xargs < $h/device/model)" "$(awk '{printf "%.0f", $1/1000}' $h/temp1_input)"; done; echo
echo "configure $(date +%T)"
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 -DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache \
  -DCMAKE_HIP_COMPILER_LAUNCHER=/usr/bin/ccache -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS=--rocm-path=$R -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=ON \
  -DRAD_HIPCC=$R/bin/hipcc -DRAD_HIP_RUNTIME=$R/lib/libamdhip64.so -DRAD_HSA_RUNTIME=$R/lib/libhsa-runtime64.so \
  > $LP.configure.log 2>&1 || { echo "CONFIGURE-FAIL"; tail -20 $LP.configure.log; exit 1; }
echo "build $(date +%T)"; t0=$(date +%s)
ninja -C $B -j32 > $LP.build.log 2>&1; r=$?
echo "build rc=$r $(( $(date +%s)-t0 ))s $(date +%T): $(tail -1 $LP.build.log | cut -c1-150)"
[ $r = 0 ] || grep -m5 -B2 -A8 'FAILED\|error:' $LP.build.log | cut -c1-250
exit $r
