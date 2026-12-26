#!/usr/bin/env bash
# trial.sh OUT_DIR: the clock manager trial (2026-12-25). Needs root step 318 (jordan can write scaling_min_freq).
# CPU only: no NPU, no root. About 10 minutes.
# A: wakebench on a steady 250 ms tick (like a GLib timer), on an A73 (cpu4) and an A53 (cpu0), with the manager in
#    observe (the baseline: never touches the clock), react (raise the clock when the wake-up starts) and predict
#    (raise it --lead-us before the predicted start). 3 rounds with the mode order rotated, 60 wake-ups per run.
# B: Jordan's four tray scripts, manager in observe / predict / observe / predict for 60 s each, with each cluster's
#    cpufreq time_in_state and total_trans before and after (the cost: extra time at a high clock, clock changes).
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
W=$H/../axi-sram-pagetables/hotcode/wakebench.py
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
for p in 0 2; do
	[ -w /sys/devices/system/cpu/cpufreq/policy$p/scaling_min_freq ] || { echo "trial: run root step 318 first"; exit 1; }
done
: > "$OUT/bench.jsonl"

tis() {	# both clusters' time at each clock (10 ms units) and their clock-change counts
	for p in 0 2; do
		d=/sys/devices/system/cpu/cpufreq/policy$p/stats
		echo "policy$p trans $(cat $d/total_trans)"
		sed "s/^/policy$p /" $d/time_in_state
	done
}

bench() {	# core mode label
	local core=$1 mode=$2 label=$3 wp
	taskset -c "$core" python3 "$W" --n 60 --warm 4 --period-ms 250 --evict-mib 0 > "$OUT/wb.tmp" &
	wp=$!	# taskset execs python: same pid
	sleep 0.3
	"$H/clockmgr" --mode "$mode" -p "$wp" --duration 17 --json "$OUT/cm.tmp" > /dev/null
	wait "$wp"
	echo "{\"label\": \"$label\", \"core\": $core, \"cm\": $(cat "$OUT/cm.tmp"), \"wb\": $(cat "$OUT/wb.tmp")}" | tee -a "$OUT/bench.jsonl"
}

orders=("observe react predict" "react predict observe" "predict observe react")
for round in 0 1 2; do
	for core in 4 0; do
		for mode in ${orders[$round]}; do bench "$core" "$mode" "cpu$core-$mode-r$round"; done
	done
done

TRAY=(-n npu-status/sram_status.py -n npu-status/gpu_status.py -n npu-status/npu_status.py -n FPGAs/tools/fpga_status.py)
i=0
for mode in observe predict observe predict; do
	tis > "$OUT/tray-$i-$mode.tis-before"
	"$H/clockmgr" --mode "$mode" "${TRAY[@]}" --duration 60 --json "$OUT/tray-$i-$mode.json" > "$OUT/tray-$i-$mode.txt"
	tis > "$OUT/tray-$i-$mode.tis-after"
	cat "$OUT/tray-$i-$mode.txt"
	i=$((i + 1))
done
rm -f "$OUT/wb.tmp" "$OUT/cm.tmp"
echo "trial done: $OUT"
