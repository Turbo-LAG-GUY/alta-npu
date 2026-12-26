#!/usr/bin/env bash
# ab-run.sh - the comparisons on the full-upgrade kernel 6.12.73-alta-up1 (Jordan 2026-12-26: "yes run the
# comparisons on this kernel"). No NPU, no /dev/alta-sram. Runs detached:
#   systemd-run --user --unit=alta-ab-up1 --collect ~/alta-npu/research/clock-manager/ab-up1/ab-run.sh
# U. uclamp (no root): the tray-like wake benchmark (wakebench.py, 100 wakes every 500 ms) under
#    plain / clock manager (predict) / uclamp.min 1024 / both, in ABBA order.
# E. energy-aware scheduling 0/1/1/0 (needs root step 322's knob watcher; waits for it up to 4 h): 150 s of the
#    normal desktop with the clock manager in observe mode timing the four tray apps, then the wake benchmark;
#    the kernel-energy-model estimate (emsample.py) over both.
# S. clock settle wait 100 -> 20 -> 5 us (needs 322): clkcost on both clusters at each value, a 10-minute soak
#    (soak.py) at 20 and, only if 20 passed, at 5. A progress line goes to PROGRESS.md before each soak, so a
#    freeze is explained after the restart (the knobs reset at reboot).
# The alta-clockmgr service is stopped for the run (it writes the same minimum-clock files) and started again at
# the end; the knobs go back to energy-aware 0 / settle 100.
set -u
H=$HOME/alta-npu/research/clock-manager
A=$H/ab-up1
WB=$HOME/alta-npu/research/axi-sram-pagetables/hotcode/wakebench.py
CM=$H/clockmgr
CC=$H/clkcost/clkcost
R=/run/alta-ab
PROG=$HOME/alta-npu/scripts/progress
CPUF=/sys/devices/system/cpu/cpufreq
OUT=$A/run-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
LOG=$OUT/run.log
TRAY=(-n npu-status/sram_status.py -n npu-status/gpu_status.py -n npu-status/npu_status.py -n FPGAs/tools/fpga_status.py)
WBARGS=(--n 100 --warm 10 --period-ms 500 --evict-mib 0 --cpu-hist)
log() { echo "$(cut -d' ' -f1 /proc/uptime) $*" | tee -a "$LOG"; sync -f "$LOG" 2>/dev/null || true; }
restore() {
  if [ -d $R/req ]; then echo 0 > $R/req/eas; echo 100 > $R/req/settle; fi
  for p in 0 2; do cat $CPUF/policy$p/cpuinfo_min_freq > $CPUF/policy$p/scaling_min_freq 2>/dev/null || true; done
  systemctl --user start alta-clockmgr
  log "restored: knobs requested back to eas 0 / settle 100, minimums at the hardware minimum, alta-clockmgr started"
}
trap 'exit 143' TERM INT
trap restore EXIT
[ "$(uname -r)" = 6.12.73-alta-up1 ] || { log "not running alta-up1: stop"; exit 1; }
{ uname -a; cat /proc/cmdline; uptime; for p in 0 2; do echo "policy$p $(cat $CPUF/policy$p/scaling_governor) min=$(cat $CPUF/policy$p/scaling_min_freq)"; done
  echo "rate_limit_us $(cat $CPUF/schedutil/rate_limit_us)"; echo "eas $(cat /proc/sys/kernel/sched_energy_aware) settle $(cat /sys/module/g12a/parameters/cpu_clk_settle_us)"
  ps -eo pid,pcpu,comm --sort=-pcpu | head -15; } > "$OUT/env.txt" 2>&1
systemctl --user stop alta-clockmgr
log "start: results in $OUT; alta-clockmgr stopped for the run"

# one wake-benchmark run under a condition, with the energy-model sampler around it
wbrun() {  # label cond
  local label=$1 cond=$2 em w c
  python3 "$A/emsample.py" > "$OUT/$label.em.json" & em=$!
  case $cond in
    plain)  python3 "$WB" "${WBARGS[@]}" > "$OUT/$label.wb.json" ;;
    uclamp) uclampset -m 1024 python3 "$WB" "${WBARGS[@]}" > "$OUT/$label.wb.json" ;;
    mgr|both)
      if [ $cond = both ]; then uclampset -m 1024 python3 "$WB" "${WBARGS[@]}" > "$OUT/$label.wb.json" & w=$!
      else python3 "$WB" "${WBARGS[@]}" > "$OUT/$label.wb.json" & w=$!; fi
      sleep 0.3
      "$CM" --mode predict -n hotcode/wakebench.py > "$OUT/$label.cm.txt" 2>&1 & c=$!
      wait $w; kill -TERM $c; wait $c ;;
  esac
  kill -TERM $em; wait $em
  log "$label: $(cat "$OUT/$label.wb.json")"
}

setknob() {  # name value: ask the 322 watcher, wait until applied
  echo "$2" > $R/req/$1 || return 1
  for _ in $(seq 40); do grep -q "$1=$2\b" $R/applied 2>/dev/null && return 0; sleep 0.25; done
  return 1
}

# ---- U: uclamp ----
i=0
for cond in plain mgr uclamp both both uclamp mgr plain; do
  i=$((i + 1)); wbrun "U$i-$cond" $cond
done

# ---- wait for root step 322 ----
n=0
while ! { [ -s $R/applied ] && [ -w $R/req/eas ]; }; do
  [ $n = 0 ] && log "waiting for root step 322 (knob watcher) for up to 4 h"
  n=$((n + 1)); [ $n -gt 1440 ] && { log "322 never ran: E and S skipped"; exit 0; }
  sleep 10
done
log "knob watcher present: $(cat $R/applied)"

# ---- E: energy-aware scheduling ----
i=0
for v in 0 1 1 0; do
  i=$((i + 1)); L="E$i-eas$v"
  setknob eas $v || { log "$L: energy-aware $v not applied (kernel refused?): skipped"; continue; }
  sleep 15
  "$CM" --mode observe "${TRAY[@]}" --rescan-s 30 > "$OUT/$L.cm.txt" 2>&1 & c=$!
  python3 "$A/emsample.py" --secs 150 > "$OUT/$L-idle.em.json"
  log "$L idle desktop: $(cat "$OUT/$L-idle.em.json")"
  wbrun "$L-wb" plain
  kill -TERM $c; wait $c
done
setknob eas 0 || log "could not put energy-aware back to 0"

# ---- S: clock settle wait ----
for v in 100 20 5; do
  setknob settle $v || { log "settle $v not applied: S stopped"; break; }
  sleep 2
  "$CC" 2 15 > "$OUT/S-settle$v-a73.tsv" 2>>"$LOG"
  "$CC" 0 15 > "$OUT/S-settle$v-a53.tsv" 2>>"$LOG"
  log "S settle=$v clkcost done"
  [ $v = 100 ] && continue
  "$PROG" axi-sram-v3 NOTE "soak STARTING at clock settle wait ${v} us (10 min, ab-up1 $OUT). If the board froze now, this is why; knobs reset at reboot"
  python3 "$A/soak.py" --secs 600 --log "$OUT/soak.log" > "$OUT/S-settle$v-soak.json"
  log "S settle=$v soak: $(cat "$OUT/S-settle$v-soak.json")"
  if grep -q '"pass": true' "$OUT/S-settle$v-soak.json"; then
    "$PROG" axi-sram-v3 NOTE "soak at settle ${v} us PASSED (no freeze, no wrong result, no kernel error)"
  else
    "$PROG" axi-sram-v3 NOTE "soak at settle ${v} us FAILED: not going lower ($OUT/S-settle$v-soak.json)"
    break
  fi
done
setknob settle 100 || log "could not put settle back to 100"
log "all done"
