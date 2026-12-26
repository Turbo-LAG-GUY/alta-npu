#!/usr/bin/env bash
# 324 - CPU clock settle wait 20 us (was 100 us) at every alta-up1 start, and now.
# Why: Jordan 2026-12-26, "yes write the settle 20 root step". The clock driver waits 100 us around each CPU clock
# change; at 20 us a change costs 1.07 instead of 1.54 ms (A73) and 0.40 instead of 0.82 ms (A53). Soaks at 20 us all
# PASSED: 2 x 10 minutes and 1 hour (~490 k clock changes, 30 k of them upward under load on all six cores, 10.86 M
# checked results, 0 wrong, 0 kernel errors, FPGA recorder quiet). research/clock-manager/ab-up1/README.md
# How:
#   - adds g12a.cpu_clk_settle_us=20 to the alta-up1 entry's kernel command line (/etc/grub.d/47_alta_full_upgrade,
#     from system/full-upgrade/; the old copy is 47_alta_full_upgrade.pre-324) and runs update-grub. Only the alta-up1
#     entry changes. v2 (the fallback) and the other entries are unchanged; their kernels don't have this knob.
#   - stops the 322 comparison watcher (alta-ab-knobs). Its stop puts settle back to 100, and it would do that by
#     itself at 23:03, undoing the next point.
#   - sets 20 now as well (only on alta-up1), so no reboot is needed.
# The boot flow is unchanged: alta_up_try, the 323 re-arm timer and the v2 fallback are not touched.
# If the new grub.cfg doesn't check out, the old 47 file is put back and update-grub runs again.
# Risk: a too-short wait could make a clock change unstable. If the board ever freezes after this: switch off and on;
# a failed start falls back to v2 (no knob), then run --revert.
# Run:    sudo bash root-steps/324-up1-settle-20-at-boot.sh
# Check:  bash root-steps/324-up1-settle-20-at-boot.sh --check       (no root)
# Revert: sudo bash root-steps/324-up1-settle-20-at-boot.sh --revert (old 47 file, update-grub, 100 now)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
REL=6.12.73-alta-up1
E=/etc/grub.d/47_alta_full_upgrade
S=$here/system/full-upgrade
NEW=$S/47_alta_full_upgrade
OLD=$S/47_alta_full_upgrade.pre-324
CFG=/boot/grub/grub.cfg
SET=/sys/module/g12a/parameters/cpu_clk_settle_us
OPT=g12a.cpu_clk_settle_us=20
mode="${1:-run}"
state() {
  echo "running: $(uname -r)"
  echo "settle now: $(cat $SET 2>/dev/null || echo 'no knob (not alta-up1)')"
  if grep -qw "$OPT" /proc/cmdline; then echo "this start's command line: has $OPT"; else echo "this start's command line: no $OPT"; fi
  if cmp -s $E "$NEW"; then echo "$E: the 324 version ($OPT)"
  elif cmp -s $E "$OLD"; then echo "$E: the old version (no $OPT)"
  else echo "$E: neither known version"; fi
  if [ ! -r $CFG ]; then echo "grub.cfg: not readable without root (the run checks it)"
  elif grep "linux.*alta-up1-$REL" $CFG | grep -qw "$OPT"; then echo "grub.cfg: alta-up1 entry has $OPT"
  else echo "grub.cfg: alta-up1 entry has no $OPT"; fi
  echo "322 watcher alta-ab-knobs: $(systemctl is-active alta-ab-knobs 2>/dev/null || true)"
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 324 FAILED "$*"; echo "324: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "324: run it with sudo" >&2; exit 1; }
[ "$mode" = run ] || [ "$mode" = --revert ] || { echo "usage: $0 [--check|--revert]" >&2; exit 2; }
trap '"$here/scripts/progress" 324 FAILED "root step stopped at line $LINENO"' ERR
[ -s "$NEW" ] && [ -s "$OLD" ] || die "missing $NEW or $OLD"
grep -qw "$OPT" "$NEW" || die "$NEW has no $OPT"
grep -qw "$OPT" "$OLD" && die "$OLD already has $OPT"
# the two files must differ only in the option
[ "$(sed "s/ $OPT//" "$NEW" | md5sum)" = "$(md5sum < "$OLD")" ] || die "$NEW differs from $OLD in more than $OPT"
cfg_ok() { # $1 = want (yes|no): grub.cfg has the alta-up1 entry, its trial block, and the option (or not)
  grep -q "menuentry 'Alta full upgrade $REL (trial)'" $CFG || return 1
  grep -q 'alta_up_try' $CFG || return 1
  if [ "$1" = yes ]; then grep "linux.*alta-up1-$REL" $CFG | grep -qw "$OPT"
  else ! grep "linux.*alta-up1-$REL" $CFG | grep -qw "$OPT"; fi
}
put() { # $1 = file to install as $E, $2 = want in grub.cfg
  install -o root -g root -m 0755 "$1" $E
  update-grub
  sync -f $CFG
  cfg_ok "$2"
}
set -x
if [ "$mode" = --revert ]; then
  "$here/scripts/progress" 324 STARTING "revert: old 47 entry (no $OPT), update-grub, settle 100 now"
  put "$OLD" no || die "grub.cfg did not check out after the revert"
  [ -e $SET ] && echo 100 > $SET
  "$here/scripts/progress" 324 DONE "reverted: alta-up1 starts with settle 100 again (100 now)"
  set +x; state; exit 0
fi
cmp -s $E "$OLD" || cmp -s $E "$NEW" || die "$E is neither the 321 version nor the 324 version (changed by someone else?)"
cfg_ok no || cfg_ok yes || die "grub.cfg has no alta-up1 entry or no alta_up_try block (run 321 first)"
"$here/scripts/progress" 324 STARTING "settle wait 20 us: $OPT on the alta-up1 entry + update-grub; stop 322 watcher; 20 now"
if ! put "$NEW" yes; then
  set +e
  put "$OLD" no; r=$?
  set -e
  die "the new grub.cfg did not check out; old 47 entry put back (grub.cfg check after putting it back: $([ $r = 0 ] && echo OK || echo FAILED))"
fi
systemctl stop alta-ab-knobs 2>/dev/null || true
if [ "$(uname -r)" = $REL ] && [ -e $SET ]; then
  echo 20 > $SET
  [ "$(cat $SET)" = 20 ] || die "the knob did not take 20"
fi
set +x
"$here/scripts/progress" 324 DONE "settle 20 us: alta-up1 command line has $OPT (grub.cfg checked); 20 now; 322 watcher stopped. Undo: --revert"
state
echo "Done. alta-up1 starts with a 20 us clock settle wait from now on, and it is 20 now."
