#!/usr/bin/env bash
# 300 - let user programs read the Mali GPU's hardware performance counters, until the next boot.
# Why: AXI SRAM consumers, track B step 1 (research/axi-sram-consumers/HANDOFF.md): before anyone writes driver code,
# find out where the Mali waits: on job-descriptor reads (JS0/JS1_WAIT_READ), on external memory (read latency
# histogram, bus stalls), idle and with CPU DDR hogs. The panfrost kernel driver has the counter interface
# (DRM_IOCTL_PANFROST_PERFCNT_ENABLE / _DUMP), but only answers it while its module parameter unstable_ioctls is Y,
# and it boots as N. Reader: research/axi-sram-consumers/gpu-counters/mali_prof (Mesa's own G52 counter tables).
# What it does: writes Y to /sys/module/panfrost/parameters/unstable_ioctls. Nothing is written to disk: the next
# boot is back to N.
# Risk: low. The parameter is marked "unsafe", so the kernel logs "Setting dangerous option unstable_ioctls -
# tainting kernel" and adds the taint flag U (cosmetic, until reboot; the kernel is already tainted O by etnaviv).
# The only ioctls it opens are the two counter ioctls (checked in the 6.12.73 source: panfrost_unstable_ioctl_check
# is called from panfrost_perfcnt.c only), the same interface Mesa's panquick and perfetto pps-producer use. One
# program at a time can hold the counters (others get EBUSY); while it does, the GPU stays powered. It does not
# touch the NPU or etnaviv.
# Run:    sudo bash ~/alta-npu/root-steps/300-mali-counters-on.sh
# Revert: reboot, or echo N | sudo tee /sys/module/panfrost/parameters/unstable_ioctls
# Verify: sudo cat /sys/module/panfrost/parameters/unstable_ioctls   (expect: Y)
#         ~/alta-npu/research/axi-sram-consumers/gpu-counters/mali_prof -t 2   (prints a counter summary)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
P=/sys/module/panfrost/parameters/unstable_ioctls
die() { "$here/scripts/progress" 300 FAILED "$*"; echo "300: $*" >&2; exit 1; }
trap '"$here/scripts/progress" 300 FAILED "root step stopped at line $LINENO"' ERR
[ "$(id -u)" -eq 0 ] || { echo "300: run it with sudo" >&2; exit 1; }
[ -e "$P" ] || die "$P is missing (panfrost not loaded?)"
if [ "$(cat "$P")" = Y ]; then
  "$here/scripts/progress" 300 NOTE "Mali counter ioctls were already on"
  exit 0
fi
"$here/scripts/progress" 300 STARTING "Mali counter ioctls on until the next boot (panfrost unstable_ioctls N -> Y)"
echo Y > "$P"
[ "$(cat "$P")" = Y ] || die "unstable_ioctls did not read back as Y"
dmesg | tail -3 | sed 's/^/  kernel: /'
"$here/scripts/progress" 300 DONE "Mali counter ioctls on until the next boot (taint U). Undo: reboot, or echo N > $P"
echo "Done: the Mali counters can be read until the next boot."
