#!/usr/bin/env bash
# run.sh RESULTS_DIR: the idea 3 timing matrix (2026-12-25, Jordan's OK; needs alta_sram allow_cached=1).
# wakebench with its hottest code pages (RESULTS_DIR/pages-236k.txt, from hotpages.py) left alone (off), copied into
# ordinary RAM (dram: the control, same mapping shape) or into the AXI SRAM (sram). Cold wakes (8 MiB streamed
# through the caches before each wake), idle and with 3 DRAM hogs, on an A53 (cpu0) and an A73 (cpu4); 3 rounds
# with the mode order rotated; plus one round of warm wakes. CPU only: no NPU, no root.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$1" && pwd)
PAGES=$R/pages-236k.txt
OUT=$R/matrix.jsonl
: > "$OUT"
[ "$(cat /sys/module/alta_sram/parameters/allow_cached)" = Y ] || { echo "allow_cached is off"; exit 1; }

bench() {  # core hogs mode evict n label
	local core=$1 hogs=$2 mode=$3 evict=$4 n=$5 label=$6 hp=""
	if [ "$hogs" != - ]; then "$H/dramhog" 120 ${hogs//,/ } & hp=$!; sleep 1; fi
	local line
	line=$(taskset -c "$core" env SRAMTEXT_MODE="$mode" SRAMTEXT_PAGES="$PAGES" SRAMTEXT_VERBOSE=1 \
		LD_PRELOAD="$H/libsramtext.so" python3 "$H/wakebench.py" --n "$n" --gap-ms 20 --evict-mib "$evict" \
		2>>"$R/sramtext.log")
	[ -n "$hp" ] && { kill "$hp"; wait "$hp" 2>/dev/null || true; }
	echo "{\"label\": \"$label\", \"core\": $core, \"hogs\": \"$hogs\", \"evict\": $evict, ${line#\{}" | tee -a "$OUT"
}

orders=("off dram sram" "dram sram off" "sram off dram")
for round in 0 1 2; do
	for set in "0 2,3,4 A53" "4 1,2,3 A73"; do
		read -r core hogs name <<<"$set"
		for load in idle hogs; do
			h=-; [ $load = hogs ] && h=$hogs
			for mode in ${orders[$round]}; do
				bench "$core" "$h" "$mode" 8 200 "$name-$load-cold-r$round"
			done
		done
	done
done
for set in "0 A53" "4 A73"; do
	read -r core name <<<"$set"
	for mode in off dram sram; do bench "$core" - "$mode" 0 300 "$name-idle-warm"; done
done
echo "matrix done: $OUT"
