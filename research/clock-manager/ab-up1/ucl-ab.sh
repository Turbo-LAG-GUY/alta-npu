#!/usr/bin/env bash
# ucl-ab.sh - the clock manager's uclamp mode vs today's predict mode (Jordan 2026-12-26: "add the uclamp mode").
# Runs detached: systemd-run --user --unit=alta-ucl-ab --collect ~/alta-npu/research/clock-manager/ab-up1/ucl-ab.sh
# W. wake test (wakebench, 100 wakes every 500 ms) under the manager: predict / predict + uclamp.min 1024 /
#    observe + uclamp.min 1024 (clamp only), ABBA.
# T. the four tray apps for 180 s each: predict vs predict + uclamp.min 1024, ABBA (the service's real job).
# alta-clockmgr is stopped for the run and started again at the end. No root, no NPU.
set -u
H=$HOME/alta-npu/research/clock-manager
A=$H/ab-up1
WB=$HOME/alta-npu/research/axi-sram-pagetables/hotcode/wakebench.py
CM=$H/clockmgr
OUT=$A/ucl-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
LOG=$OUT/run.log
TRAY=(-n npu-status/sram_status.py -n npu-status/gpu_status.py -n npu-status/npu_status.py -n FPGAs/tools/fpga_status.py)
WBARGS=(--n 100 --warm 10 --period-ms 500 --evict-mib 0 --cpu-hist)
log() { echo "$(cut -d' ' -f1 /proc/uptime) $*" | tee -a "$LOG"; }
trap 'exit 143' TERM INT
trap 'systemctl --user start alta-clockmgr; log "alta-clockmgr started again"' EXIT
systemctl --user stop alta-clockmgr
log "start: $OUT"
i=0
for cond in mgr mgrucl ucl ucl mgrucl mgr; do
  i=$((i + 1)); L="W$i-$cond"
  case $cond in
    mgr) args=(--mode predict) ;;
    mgrucl) args=(--mode predict --uclamp-min 1024) ;;
    ucl) args=(--mode observe --uclamp-min 1024) ;;
  esac
  python3 "$WB" "${WBARGS[@]}" > "$OUT/$L.wb.json" & w=$!
  sleep 0.3
  "$CM" "${args[@]}" -n hotcode/wakebench.py > "$OUT/$L.cm.txt" 2>&1 & c=$!
  wait $w; kill -TERM $c; wait $c
  log "$L: $(cat "$OUT/$L.wb.json")"
done
i=0
for cond in mgr mgrucl mgrucl mgr; do
  i=$((i + 1)); L="T$i-$cond"
  args=(--mode predict); [ $cond = mgrucl ] && args+=(--uclamp-min 1024)
  "$CM" "${args[@]}" "${TRAY[@]}" --duration 180 > "$OUT/$L.cm.txt" 2>&1
  log "$L: $(grep -E 'status.py|cluster' "$OUT/$L.cm.txt" | tr -s ' ' | tr '\n' '|')"
done
log "all done"
