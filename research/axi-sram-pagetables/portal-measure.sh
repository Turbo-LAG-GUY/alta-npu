#!/usr/bin/env bash
# portal-measure.sh [SECS=60] [PATTERN]: idea 1 / idea 3 upper bounds for a game under FEX (findings section 7 item 6).
# Needs the CPU counters: the full-upgrade kernel (root step 321, counters at every boot) or root step 313 (until
# reboot). CPU only, no root, no NPU (Steam may be open). Start the game, get into a level (moving, not a menu), run this.
# Measures every matching process (FEX runs the game as an emulated x86 process; PATTERN defaults to Portal / HL2
# binaries) with measure_programs.py, plus both clusters' time at each clock and clock changes over the same window.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
SECS=${1:-60}
PAT=${2:-'hl2_linux|portal_linux|portal2_linux|hl2\.exe|portal2\.exe'}
ls /sys/bus/event_source/devices/ | grep -q armv8_pmuv3 || { echo "no CPU counters: boot the upgrade kernel or run root step 313"; exit 1; }
mapfile -t PIDS < <(pgrep -f -- "$PAT" | grep -vx "$$" || true)
[ ${#PIDS[@]} -gt 0 ] || { echo "no process matches '$PAT': start the game first"; exit 1; }
OUT=$H/results/portal-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
args=()
for p in "${PIDS[@]}"; do
	c=$(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-80)
	echo "$p $c" >> "$OUT/targets.txt"
	args+=("$p:$(basename "$(tr '\0' '\n' < /proc/$p/cmdline | grep -E "$PAT" | head -1)" | cut -c1-15)")
done
cat "$OUT/targets.txt"
B=/sys/devices/system/cpu/cpufreq
for p in 0 2; do { echo "trans $(cat $B/policy$p/stats/total_trans)"; cat $B/policy$p/stats/time_in_state; } > "$OUT/policy$p.before"; done
RAW=$OUT/perf-raw.txt python3 "$H/measure_programs.py" "$SECS" "${args[@]}" | tee "$OUT/bounds.txt"
for p in 0 2; do { echo "trans $(cat $B/policy$p/stats/total_trans)"; cat $B/policy$p/stats/time_in_state; } > "$OUT/policy$p.after"; done
echo "saved in $OUT"
