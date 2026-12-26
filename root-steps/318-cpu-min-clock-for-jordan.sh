#!/usr/bin/env bash
# 318 - let jordan's programs set the CPUs' minimum clock (cpufreq scaling_min_freq), until the next reboot.
# Gives the two minimum-clock files, /sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq (the A53s, cpu0-1) and
#   policy2/scaling_min_freq (the A73s, cpu2-5), group jordan and mode 0664. Installs nothing and changes no value.
# Why: the clock manager (~/alta-npu/research/clock-manager/) raises a cluster's minimum clock just before a predicted
#   short wake-up and drops it straight after. schedutil lowers the clock in every idle gap, and a short wake-up at the
#   full clock takes half the time on an A73 (7.8 -> 3.8 ms, research/axi-sram-pagetables/README.md, 2026-12-25). The
#   kernel has no per-task clamp (CONFIG_UCLAMP_TASK is not set), so this file is the user-space lever that is left.
#   Jordan 2026-12-25: "yes write the min clock root step and build the manager".
# What jordan's programs can then do: write a frequency to those two files (the cluster then never runs slower than
#   it). Thermal limits still win: cpufreq turns the minimum into a QoS request, and a thermal cap on the maximum
#   overrides it. A wrong value can only cost power and heat (a cluster held at a high clock), never correctness.
# Risk: low. chgrp + chmod on two sysfs files; no driver, governor or frequency change.
# Run:    sudo bash ~/alta-npu/root-steps/318-cpu-min-clock-for-jordan.sh
#         bash ~/alta-npu/root-steps/318-cpu-min-clock-for-jordan.sh --check    (no root: owners, modes and values)
#         sudo bash ~/alta-npu/root-steps/318-cpu-min-clock-for-jordan.sh --revert
#           (back to root:root 0644, and both minimums back to the hardware minimum)
# Undo also: a reboot (sysfs ownership isn't kept across boots).
set -uo pipefail
KIT=/home/jordan/alta-npu
FILES=(/sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq /sys/devices/system/cpu/cpufreq/policy2/scaling_min_freq)
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  --revert) MODE=revert ;;
  "") ;;
  *) echo "318: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "318: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
show() {
  for f in "${FILES[@]}"; do
    d=$(dirname "$f")
    echo "  $f: $(stat -c '%U:%G %a' "$f"), min $(cat "$f") kHz (hardware min $(cat "$d/cpuinfo_min_freq"), max $(cat "$d/scaling_max_freq"), cpus $(cat "$d/related_cpus"))"
  done
}

# ---- pre-flight ----
for f in "${FILES[@]}"; do [ -f "$f" ] || die "$f missing"; done
[ "$(cat /sys/devices/system/cpu/cpufreq/policy2/related_cpus)" = "2 3 4 5" ] || die "policy2 isn't cpu2-5 (unexpected CPU layout)"
id jordan > /dev/null 2>&1 || die "no user jordan"
echo "318: now:"; show
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo"

if [ "$MODE" = revert ]; then
  prog 318 STARTING "revert: minimum-clock files back to root:root 0644, minimums to the hardware minimum"
  for f in "${FILES[@]}"; do
    chown root:root "$f"; chmod 0644 "$f"
    cat "$(dirname "$f")/cpuinfo_min_freq" > "$f"
  done
  echo "318: after revert:"; show
  prog 318 DONE "reverted: $(for f in "${FILES[@]}"; do echo -n "$(basename "$(dirname "$f")") $(stat -c '%U:%G %a' "$f") min $(cat "$f"); "; done)"
  exit 0
fi

prog 318 STARTING "minimum-clock files (policy0, policy2) to group jordan, mode 0664, until reboot"
for f in "${FILES[@]}"; do
  chgrp jordan "$f" || die "chgrp $f failed"
  chmod 0664 "$f" || die "chmod $f failed"
done
# prove it: jordan writes the value that is already there (no change)
for f in "${FILES[@]}"; do
  v=$(cat "$f")
  sudo -u jordan sh -c "echo $v > $f" || die "jordan still can't write $f"
done
echo "318: after:"; show
prog 318 DONE "jordan can set the minimum clock until reboot: $(for f in "${FILES[@]}"; do echo -n "$(basename "$(dirname "$f")") $(stat -c '%U:%G %a' "$f") min $(cat "$f"); "; done)"
echo "318: done. Undo: sudo bash $0 --revert (or reboot)."
