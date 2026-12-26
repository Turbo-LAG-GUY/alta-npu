#!/usr/bin/env bash
# 320 - let jordan set the CPU clusters' minimum clock at every boot (root step 318 lasts only until a reboot).
# Why: Jordan 2026-12-26, "let's run through this a-f" (research/axi-sram-v3-findings.md section 7, item 3: the clock
# manager as a service). The manager (alta-clockmgr user unit) raises policy0/policy2 scaling_min_freq just before
# the tray scripts' predicted wake-ups: 1.96x faster wake-ups on an A73 in the trial, clock raised ~4% of the time.
# What it does: installs /usr/local/sbin/alta-cpu-min-clock-perms and alta-cpu-min-clock-perms.service (oneshot,
# multi-user.target), enables and starts it: chgrp jordan + chmod 0664 on the two scaling_min_freq files, values
# unchanged. Thermal limits still apply over a raised minimum. Root-owned copies, so jordan can't change what root runs.
# Run:    sudo bash root-steps/320-cpu-min-clock-every-boot.sh          (no reboot needed)
# Check:  bash root-steps/320-cpu-min-clock-every-boot.sh --check       (no root)
# Revert: sudo bash root-steps/320-cpu-min-clock-every-boot.sh --revert (also puts the files back to root 0644 now)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
B=/sys/devices/system/cpu/cpufreq
U=alta-cpu-min-clock-perms.service
mode="${1:-run}"
state() {
  for p in 0 2; do echo "policy$p scaling_min_freq: $(stat -c '%U:%G %a' $B/policy$p/scaling_min_freq) = $(cat $B/policy$p/scaling_min_freq)"; done
  echo "$U: enabled=$(systemctl is-enabled $U 2>/dev/null || true) active=$(systemctl is-active $U 2>/dev/null || true)"
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 320 FAILED "$*"; echo "320: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "320: run it with sudo" >&2; exit 1; }
trap '"$here/scripts/progress" 320 FAILED "root step stopped at line $LINENO"' ERR
set -x
if [ "$mode" = --revert ]; then
  "$here/scripts/progress" 320 STARTING "revert: remove $U, minimum-clock files back to root 0644, minimums to the hardware minimum"
  systemctl disable --now $U || true
  rm -f /etc/systemd/system/$U /usr/local/sbin/alta-cpu-min-clock-perms
  systemctl daemon-reload
  for p in 0 2; do
    cat $B/policy$p/cpuinfo_min_freq > $B/policy$p/scaling_min_freq
    chown root:root $B/policy$p/scaling_min_freq; chmod 0644 $B/policy$p/scaling_min_freq
  done
  "$here/scripts/progress" 320 DONE "reverted: no boot unit; minimum-clock files root 0644"
  set +x; state; exit 0
fi
[ "$mode" = run ] || { echo "usage: $0 [--check|--revert]" >&2; exit 2; }
id jordan >/dev/null || die "no user jordan"
"$here/scripts/progress" 320 STARTING "install $U + /usr/local/sbin/alta-cpu-min-clock-perms (minimum-clock files group jordan 0664 at every boot)"
install -o root -g root -m 0755 "$here/system/cpu-min-clock/alta-cpu-min-clock-perms" /usr/local/sbin/alta-cpu-min-clock-perms
install -o root -g root -m 0644 "$here/system/cpu-min-clock/$U" /etc/systemd/system/$U
systemctl daemon-reload
systemctl enable $U
systemctl restart $U
for p in 0 2; do
  [ "$(stat -c '%G %a' $B/policy$p/scaling_min_freq)" = "jordan 664" ] || die "policy$p scaling_min_freq is not group jordan 0664"
done
set +x
"$here/scripts/progress" 320 DONE "minimum-clock files group jordan 0664 now and at every boot ($U enabled). Undo: --revert"
state
echo "Done. The clock manager's user unit can now start at every login."
