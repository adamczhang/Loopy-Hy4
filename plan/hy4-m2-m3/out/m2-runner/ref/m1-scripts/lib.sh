# start_rad/stop_rad helpers (source after env.sh). Track only the PID started here.
RADPID=
temps() { for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = nvme ] && printf '%s %s°C; ' "$(xargs < $h/device/model)" "$(awk '{printf "%.0f", $1/1000}' $h/temp1_input)"; done; echo; }
maxtemp() { temps | grep -o '[0-9]*°C' | tr -d '°C' | sort -n | tail -1; }
gpu_idle() {  # cards 03 and 09 idle: low busy, low VRAM, no other radiance
  local ok=0 d
  for d in 03 09; do P=/sys/bus/pci/devices/0000:$d:00.0
    local b=$(cat $P/gpu_busy_percent) v=$(( $(cat $P/mem_info_vram_used)/1048576 ))
    echo "card $d busy=$b% vram=${v}MiB"; { [ "$b" -le 10 ] && [ "$v" -le 2048 ]; } || ok=1; done
  pgrep -af '^[^ ]*/bin/radiance( |$)' && ok=1
  return $ok
}
stop_rad() {
  if [ -n "${RADPID:-}" ]; then
    kill -TERM "$RADPID" 2>/dev/null || true
    for _ in $(seq 1 180); do kill -0 "$RADPID" 2>/dev/null || break; sleep 1; done
    kill -0 "$RADPID" 2>/dev/null && echo "WARN server $RADPID still alive after 180s"
    wait "$RADPID" 2>/dev/null || true; echo "server stopped $(date +%T)"; RADPID=
  fi
}
# start_rad BIN CONFIG OUTDIR [ENV=VAL ...]; retries the known start SIGSEGV up to 3 tries
start_rad() {
  local bin=$1 config=$2 out=$3; shift 3; mkdir -p "$out"
  local try t0
  if [ "$(maxtemp)" -ge 81 ]; then
    while [ "$(maxtemp)" -gt 75 ]; do echo "drive $(maxtemp)°C: paused $(date +%T) (resume at 75)"; temps; sleep 60; done; fi
  for try in $(seq 1 ${MAXTRY:-3}); do
    t0=$(date +%s)
    env -u RADIANCE_LOOP_PASSES "$@" "$bin" --config "$config" > "$out/server.try$try.log" 2>&1 &
    RADPID=$!
    for _ in $(seq 1 900); do
      if ! kill -0 "$RADPID" 2>/dev/null; then wait "$RADPID"; local rc=$?
        echo "try $try exited rc=$rc after $(( $(date +%s)-t0 ))s"; RADPID=; break; fi
      if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/v1/models" > "$out/models.json" 2>/dev/null; then
        echo "READY try $try after $(( $(date +%s)-t0 ))s"; ln -sf "server.try$try.log" "$out/server.log"; return 0; fi
      sleep 2
    done
    [ -n "$RADPID" ] && { echo "try $try not ready in 1800s"; tail -30 "$out/server.try$try.log"; stop_rad; return 1; }
    tail -15 "$out/server.try$try.log" | cut -c1-300
    grep -q 'bundle_code_object\|Segmentation\|SIGSEGV' "$out/server.try$try.log" || return 1
    echo "known start crash, retrying"
  done
  return 1
}
mem_snap() { [ -n "$RADPID" ] && grep -E 'VmHWM|VmRSS' /proc/$RADPID/status | tr '\n' ' '; free -g | awk '/Mem/{print "| ram used",$3,"avail",$7}'; }
