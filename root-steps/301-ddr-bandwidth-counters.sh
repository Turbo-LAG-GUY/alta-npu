#!/usr/bin/env bash
# 301 - let user programs read the DDR controller's bandwidth counters (meson_ddr_bw), until the next boot.
# Why: AXI SRAM consumers, track B (2026-11-30, Jordan: "go with (a) and measure Portal's DDR use"): B1 showed the
# Mali loses 2-8x when the CPUs saturate DDR. Whether that matters depends on how much DDR a real game's CPU side
# uses. The DRAM controller counts bytes per AXI port (CPU = arm, GPU = gpu, NPU = nna, display = vpu_read1, ...)
# through the perf PMU meson_ddr_bw, but a system-wide perf event needs kernel.perf_event_paranoid <= 0, and this
# board boots with 2. Reader: research/axi-sram-consumers/ddr-use/ddr_rec.py (perf stat -a -I).
# What it does: sysctl kernel.perf_event_paranoid=0 until the next boot. Nothing is written to /etc/sysctl.d.
# (Root step 230 set -1 on an earlier boot; 0 is enough here: CPU-wide and uncore events for any user, no raw
# tracepoint access.)
# Risk: low. Any local user can run system-wide perf counters until the next boot (single-user board).
# Run:    sudo bash ~/alta-npu/root-steps/301-ddr-bandwidth-counters.sh
# Revert: sudo sysctl -w kernel.perf_event_paranoid=2   (or reboot)
# Verify: cat /proc/sys/kernel/perf_event_paranoid   (expect 0 or lower)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
die() { "$here/scripts/progress" 301 FAILED "$*"; echo "301: $*" >&2; exit 1; }
trap '"$here/scripts/progress" 301 FAILED "root step stopped at line $LINENO"' ERR
[ "$(id -u)" -eq 0 ] || { echo "301: run it with sudo" >&2; exit 1; }
[ -d /sys/bus/event_source/devices/meson_ddr_bw ] || die "no meson_ddr_bw PMU on this boot"
cur=$(cat /proc/sys/kernel/perf_event_paranoid)
if [ "$cur" -le 0 ]; then
  "$here/scripts/progress" 301 NOTE "perf_event_paranoid already $cur"
  exit 0
fi
"$here/scripts/progress" 301 STARTING "perf_event_paranoid $cur -> 0 until the next boot (DDR bandwidth counters for the user)"
sysctl -w kernel.perf_event_paranoid=0
[ "$(cat /proc/sys/kernel/perf_event_paranoid)" -le 0 ] || die "perf_event_paranoid did not change"
"$here/scripts/progress" 301 DONE "perf_event_paranoid 0 until the next boot. Undo: sysctl -w kernel.perf_event_paranoid=$cur"
echo "Done: DDR bandwidth counters readable until the next boot."
