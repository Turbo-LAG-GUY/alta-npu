#!/usr/bin/env bash
# 323 - make the full-upgrade kernel 6.12.73-alta-up1 the default start, keeping the way back to v2.
# Why: Jordan 2026-12-26, "then make the root step to make this the default", after its trial start passed all 23
# checks (alta-filecache/kernel-v3-upgrade/check-up1.sh).
# How: the same pattern that keeps v2 the default today. GRUB's 47 block (installed by 321, unchanged here) starts
# alta-up1 only while alta_up_try=1 in /boot/efi/alta-trial.env and clears it BEFORE starting. This step adds
# alta-up1-rearm.timer: 3 minutes after an alta-up1 start that looks good (v2 file cache, no stale copies, no kernel
# oops/BUG, desktop up) it sets alta_up_try=1 again. So:
#   - a good start keeps alta-up1 the default;
#   - a start that hangs or crashes before the 3-minute check: switch off and on, v2 (today's usual kernel) starts,
#     and alta-up1 stays off until this step (or 321 --arm) is run again;
#   - a reboot within 3 minutes of an alta-up1 start also falls back to v2 once (as with v2 today).
# GRUB files and grub.cfg are not touched (no update-grub). Kernel settings stay as tested: energy-aware OFF,
# clock settle wait 100 us. Also arms the next start now.
# Run:    sudo bash root-steps/323-up1-default-kernel.sh          (next start = alta-up1, and after that as long as it starts well)
# Check:  bash root-steps/323-up1-default-kernel.sh --check       (no root)
# Revert: sudo bash root-steps/323-up1-default-kernel.sh --revert (re-arm timer removed, next start = v2)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
REL=6.12.73-alta-up1
ENV=/boot/efi/alta-trial.env
S=$here/system/full-upgrade
T=alta-up1-rearm.timer
mode="${1:-run}"
state() {
  echo "running: $(uname -r)"
  echo "trial env: $(grep -E '^alta_(up_)?try=' $ENV 2>/dev/null | tr '\n' ' ')"
  echo "$T: enabled=$(systemctl is-enabled $T 2>/dev/null || true) active=$(systemctl is-active $T 2>/dev/null || true)"
  if [ ! -r /boot/grub/grub.cfg ]; then echo "grub.cfg: not readable without root (the run checks it)"
  elif grep -q "menuentry 'Alta full upgrade $REL (trial)'" /boot/grub/grub.cfg; then echo "grub.cfg has the alta-up1 entry"
  else echo "grub.cfg: NO alta-up1 entry"; fi
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 323 FAILED "$*"; echo "323: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "323: run it with sudo" >&2; exit 1; }
trap '"$here/scripts/progress" 323 FAILED "root step stopped at line $LINENO"' ERR
set -x
if [ "$mode" = --revert ]; then
  "$here/scripts/progress" 323 STARTING "revert: remove $T, alta_up_try=0 (next start = v2)"
  systemctl disable --now $T || true
  rm -f /etc/systemd/system/$T /etc/systemd/system/alta-up1-rearm.service /usr/local/sbin/alta-up1-rearm
  systemctl daemon-reload
  grub-editenv $ENV set alta_up_try=0; sync -f $ENV
  "$here/scripts/progress" 323 DONE "reverted: no re-arm, next start = v2"
  set +x; state; exit 0
fi
[ "$mode" = run ] || { echo "usage: $0 [--check|--revert]" >&2; exit 2; }
[ -e /boot/alta-up1-$REL.gz ] && [ -e /boot/initrd.img-$REL ] && [ -e /boot/alta-up1.dtb ] && [ -d /lib/modules/$REL ] \
  || die "alta-up1 is not installed (root step 321)"
grep -q "menuentry 'Alta full upgrade $REL (trial)'" /boot/grub/grub.cfg || die "grub.cfg has no alta-up1 entry"
grep -q 'alta_up_try' /boot/grub/grub.cfg || die "grub.cfg has no alta_up_try block"
[ -s $ENV ] || die "no $ENV"
"$here/scripts/progress" 323 STARTING "make $REL the default: install $T (re-arm after a good start), arm the next start"
install -o root -g root -m 0755 $S/alta-up1-rearm /usr/local/sbin/alta-up1-rearm
install -o root -g root -m 0644 $S/alta-up1-rearm.service /etc/systemd/system/alta-up1-rearm.service
install -o root -g root -m 0644 $S/$T /etc/systemd/system/$T
systemctl daemon-reload
systemctl enable $T
grub-editenv $ENV set alta_up_try=1; sync -f $ENV
grep -q '^alta_up_try=1$' $ENV || die "alta_up_try did not stick"
grep -q '^alta_try=1$' $ENV || echo "note: alta_try is not 1, so a failed alta-up1 start falls back to GRUB's plain default, not v2"
set +x
"$here/scripts/progress" 323 DONE "$REL is the default (re-armed 3 min after each good start; a failed start falls back to v2). Undo: --revert"
state
echo "Done. The next start is $REL, and it stays the default as long as it starts well."
