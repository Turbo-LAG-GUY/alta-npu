#!/usr/bin/env bash
# 312 - start the FPGA hang recorder (fpgarec.py daemon) at every boot, as jordan, before anyone logs in.
# Written 2026-12-24 by the FPGA acceleration session, for ~/alta-npu/fpga (README.md).
# Why: the Tang Nano 20K (flashed with the recorder, TF-card ring) only learns about a freeze if the Alta keeps
#   sending it records. A user service would start at login and stop at logout (linger is off for jordan), so a
#   freeze before login, or while nobody is logged in, would go unrecorded. A system unit runs from boot to shutdown.
# What it does:
#   installs /etc/systemd/system/alta-fpga-recorder.service (from ../system/fpga-recorder/, checked against
#   SHA256SUMS), then enables and starts it. The service runs ~/alta-npu/fpga/fpgarec.py daemon AS JORDAN (User=jordan,
#   not root): socket /run/alta-fpga-recorder/recorder.sock (fpgarec.py finds it by itself), saved ring tails in
#   ~/Documents/AI_Projects/fpga-recorder/dumps, log in the journal.
#   No new permissions: /dev/tangnano20k is group plugdev (step 311) and jordan is in plugdev.
#   Nothing else changes. No kernel, udev or GRUB change.
# Using the port for something else (no sudo needed): fpgarec.py release [S] closes it for S seconds (default 600)
#   after a stop mark (so the pause is not counted as a freeze); fpgarec.py resume takes it back.
# Risk: low. If the FPGA is unplugged or not loaded, the daemon waits and logs once. Stopping the service writes a stop
#   mark first, so reboots are recorded as clean.
# Run:    sudo bash ~/alta-npu/root-steps/312-fpga-recorder-at-boot.sh
#         bash ~/alta-npu/root-steps/312-fpga-recorder-at-boot.sh --check     (no root: pre-flight only)
# Revert: sudo systemctl disable --now alta-fpga-recorder
#         sudo rm /etc/systemd/system/alta-fpga-recorder.service; sudo systemctl daemon-reload
# Verify: systemctl status alta-fpga-recorder
#         python3 ~/alta-npu/fpga/fpgarec.py status          (recs= climbs by one a second)
#         journalctl -u alta-fpga-recorder -b
set -uo pipefail
KIT=/home/jordan/alta-npu
SRC=$KIT/system/fpga-recorder
UNIT=alta-fpga-recorder.service
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  "") ;;
  *) echo "312: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "312: REFUSED: $*" >&2; exit 1; }
fail() { echo "312: FAILED: $*" >&2; [ "$MODE" = run ] && prog 312 FAILED "$*"; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }

# ---- pre-flight ----
( cd "$SRC" && sha256sum --quiet -c SHA256SUMS ) || die "files in $SRC differ from SHA256SUMS (changed after review?)"
[ -x /usr/bin/python3 ] || die "/usr/bin/python3 missing"
id -nG jordan | tr ' ' '\n' | grep -qx plugdev || die "jordan is not in plugdev (the tty is root:plugdev 0660)"
[ -f /etc/udev/rules.d/70-tang-nano-20k.rules ] || die "step 311 (udev rule) not in effect"
/usr/bin/python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$KIT/fpga/fpgarec.py" \
  || die "fpgarec.py does not parse"      # parse only: py_compile under sudo would leave a root-owned __pycache__
if [ -e /dev/tangnano20k ]; then TTY="present ($(readlink /dev/tangnano20k))"; else TTY="absent (the daemon will wait for it)"; fi
OTHER="$(pgrep -u jordan -af 'fpgarec\.py.* daemon' || true)"
echo "312: pre-flight OK (unit matches SHA256SUMS, jordan in plugdev, step 311 in effect, /dev/tangnano20k $TTY)"
[ -n "$OTHER" ] && echo "312: note: a hand-started daemon holds the port: $OTHER  (stop it, or the service waits for the port)"
[ "$MODE" = check ] && { echo "312: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

prog 312 STARTING "FPGA hang recorder at boot: $UNIT (fpgarec.py daemon as jordan)"
install -m 0644 -o root -g root "$SRC/$UNIT" "/etc/systemd/system/$UNIT"
systemctl daemon-reload
systemd-analyze verify "/etc/systemd/system/$UNIT" 2>&1 | grep -v '^$' | sed 's/^/    verify: /' || true
systemctl enable "$UNIT" || fail "systemctl enable $UNIT"
systemctl restart "$UNIT" || fail "$UNIT did not start: journalctl -u ${UNIT%.service}"
sleep 6
systemctl is-active -q "$UNIT" || fail "$UNIT is not running: journalctl -u ${UNIT%.service}"
echo "312: $UNIT running; its log so far:"
journalctl -u "$UNIT" -b --no-pager -o cat | tail -n 8 | sed 's/^/    /'
ST="$(runuser -u jordan -- /usr/bin/python3 "$KIT/fpga/fpgarec.py" status 2>&1 || true)"
echo "312: fpgarec.py status: $ST"

printf '| %s | FPGA hang recorder at boot (root step 312) | /etc/systemd/system/%s (enabled): fpgarec.py daemon as jordan from boot to shutdown, socket /run/alta-fpga-recorder/recorder.sock, ring tails to ~/Documents/AI_Projects/fpga-recorder/dumps. Revert: see the step header |\n' \
  "$(date +%F)" "$UNIT" >> "$KIT/CHANGELOG.md"
prog 312 DONE "$UNIT enabled + running; status: ${ST:0:120}"
echo "312: done"
