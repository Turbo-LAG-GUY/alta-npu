#!/usr/bin/env bash
# 316 - eject the FPGA's file store safely at shutdown and reboot (before udisks, the recorder daemon and ~/FPGA stop).
# Written 2026-12-25 by the FPGA acceleration session, for ~/alta-npu/fpga (README.md, "File store on the TF card").
# Why: on the 2026-12-25 16:58 reboot the system stopped udisks2, alta-fpga-recorder and ~/Documents at 16:58:13-14,
#   and jordan's user manager stopped alta-fpgafs.service (whose ExecStop is the safe eject) only at 16:58:19. By then
#   nothing could carry its writes to the FPGA, and the store came back with "FAT-fs (loop40): Volume was not properly
#   unmounted". The store was empty, so nothing was lost, but a file copied just before a reboot could be. A user unit
#   can't be ordered against system units; a system unit can.
# What it does:
#   installs /usr/local/sbin/alta-fpga-store-eject (0755 root) and /etc/systemd/system/alta-fpga-store-eject.service
#   from ../system/fpga-recorder/ (checked against SHA256SUMS: root runs only these reviewed copies, never a file
#   from /home), then enables and starts the unit. Starting does nothing (ExecStart=/bin/true). At shutdown the unit
#   is stopped before alta-fpga-recorder, udisks2, user@1000 and ~/Documents (it is ordered After them). Its ExecStop:
#   1. stops jordan's alta-fpgafs.service the normal way: flush, unmount through udisks, drop the loop device, and
#      fpgafs saves its local copy as cleanly stopped (so it isn't emptied at every reboot);
#   2. if a loop device still backs onto ~/FPGA/storage.img, flushes and unmounts it directly, then detaches it.
#   Nothing else changes. Logout without shutdown already works (the user unit's own ExecStop).
# Risk: low. With no store attached the stop is a no-op. A large unflushed copy makes shutdown wait for the card
#   (~28 KB/s; TimeoutStopSec 15 min); that is the point.
# Run:    sudo bash ~/alta-npu/root-steps/316-fpga-store-eject-at-shutdown.sh
#         bash ~/alta-npu/root-steps/316-fpga-store-eject-at-shutdown.sh --check     (no root: pre-flight only)
# Revert: sudo bash ~/alta-npu/root-steps/316-fpga-store-eject-at-shutdown.sh --revert
# Verify: systemctl status alta-fpga-store-eject      (active (exited))
#         after the next reboot: journalctl -b -1 -u alta-fpga-store-eject   ("stopping jordan's alta-fpgafs.service")
#         and no "Volume was not properly unmounted" in journalctl -k -b
set -uo pipefail
KIT=/home/jordan/alta-npu
SRC=$KIT/system/fpga-recorder
UNIT=alta-fpga-store-eject.service
BIN=alta-fpga-store-eject
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  --revert) MODE=revert ;;
  "") ;;
  *) echo "316: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "316: REFUSED: $*" >&2; exit 1; }
fail() { echo "316: FAILED: $*" >&2; [ "$MODE" = run ] && prog 316 FAILED "$*"; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }

if [ "$MODE" = revert ]; then
  [ "$(id -u)" -eq 0 ] || die "run with sudo"
  systemctl disable --now "$UNIT" 2>/dev/null       # stopping it runs one eject now: the store is detached
  rm -f "/etc/systemd/system/$UNIT" "/usr/local/sbin/$BIN"
  systemctl daemon-reload
  echo "316: reverted ($UNIT and /usr/local/sbin/$BIN removed). If the store was attached, the stop ejected it:"
  echo "316: attach it again with the FPGA Storage launcher or: ~/Documents/AI_Projects/.venv/bin/python ~/alta-npu/fpga/fpgafs.py attach"
  printf '| %s | FPGA store eject at shutdown REVERTED (root step 316 --revert) | %s and /usr/local/sbin/%s removed |\n' \
    "$(date +%F)" "$UNIT" "$BIN" >> "$KIT/CHANGELOG.md"
  prog 316 DONE "reverted: $UNIT removed"
  exit 0
fi

# ---- pre-flight ----
( cd "$SRC" && sha256sum --quiet -c SHA256SUMS ) || die "files in $SRC differ from SHA256SUMS (changed after review?)"
[ -f "$SRC/$BIN" ] && [ -f "$SRC/$UNIT" ] || die "$SRC/$BIN or $SRC/$UNIT missing"
sh -n "$SRC/$BIN" || die "$BIN does not parse"
[ -f /etc/systemd/system/alta-fpga-recorder.service ] || die "step 312 (the recorder at boot) not in effect"
grep -qx user_allow_other /etc/fuse.conf || echo "316: note: step 315 not in effect (no store can be attached without it)"
OUT="$(DRYRUN=1 sh "$SRC/$BIN" 2>&1)"
echo "316: pre-flight OK (files match SHA256SUMS, step 312 in effect). A shutdown now would do:"
echo "$OUT" | sed 's/^/    /'
[ "$MODE" = check ] && { echo "316: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

prog 316 STARTING "FPGA file store safe eject at shutdown: $UNIT"
install -m 0755 -o root -g root "$SRC/$BIN" "/usr/local/sbin/$BIN"
install -m 0644 -o root -g root "$SRC/$UNIT" "/etc/systemd/system/$UNIT"
systemctl daemon-reload
systemd-analyze verify "/etc/systemd/system/$UNIT" 2>&1 | grep -v '^$' | sed 's/^/    verify: /' || true
systemctl enable "$UNIT" || fail "systemctl enable $UNIT"
systemctl start "$UNIT" || fail "$UNIT did not start: journalctl -u ${UNIT%.service}"
systemctl is-active -q "$UNIT" || fail "$UNIT is not active"
ORDER="$(systemctl show -p After --value "$UNIT" | tr ' ' '\n' | grep -E 'alta-fpga-recorder|udisks2|user@1000|Documents' | tr '\n' ' ')"
echo "316: $UNIT enabled and active (exited); it stops before: $ORDER"

printf '| %s | FPGA file store safe eject at shutdown (root step 316) | /etc/systemd/system/%s (enabled) + /usr/local/sbin/%s: at shutdown stops alta-fpgafs.service (flush, udisks unmount, clean local copy) before udisks2, alta-fpga-recorder, user@1000 and ~/Documents stop; direct umount as a fallback. Revert: --revert |\n' \
  "$(date +%F)" "$UNIT" "$BIN" >> "$KIT/CHANGELOG.md"
prog 316 DONE "$UNIT enabled; stops before: $ORDER"
echo "316: done"
