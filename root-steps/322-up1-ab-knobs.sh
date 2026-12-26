#!/usr/bin/env bash
# 322 - let jordan's comparison runs switch two kernel knobs on the alta-up1 kernel, for THIS boot only.
# Why: Jordan 2026-12-26, "yes run the comparisons on this kernel" (findings section 7 item f / d: energy-aware
# scheduling on vs off, and the CPU clock notifiers' settle wait 100 / 20 / 5 us with a soak test).
# The two knobs are root-only, and /proc/sys files can't be given to a group, so this starts a small root watcher
# (transient system unit alta-ab-knobs, gone at reboot) that copies jordan's requests from /run/alta-ab/req/ to:
#   /proc/sys/kernel/sched_energy_aware          accepted: 0 1
#   /sys/module/g12a/parameters/cpu_clk_settle_us accepted: 100 50 20 10 5
# Anything else is ignored (polled every 0.5 s). The watcher stops by itself after 8 hours; stopping it (or the 8 hours, or --stop) puts
# both back to the boot values (energy-aware 0, settle 100). A reboot also starts with the boot values.
# Risk: a short settle wait might be unstable (the waits may also give the PWM CPU regulator time to settle before
# the higher clock). The soak test checks this; if the board freezes, switch it off and on: the knobs reset.
# Run:    sudo bash root-steps/322-up1-ab-knobs.sh          (only while running 6.12.73-alta-up1)
# Check:  bash root-steps/322-up1-ab-knobs.sh --check       (no root)
# Stop:   sudo bash root-steps/322-up1-ab-knobs.sh --stop   (knobs back to the boot values now)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
U=alta-ab-knobs
D=/run/alta-ab
EAS=/proc/sys/kernel/sched_energy_aware
SET=/sys/module/g12a/parameters/cpu_clk_settle_us
mode="${1:-run}"
state() {
  echo "running: $(uname -r)"
  echo "$U: $(systemctl is-active $U 2>/dev/null || true)"
  echo "energy-aware now: $(cat $EAS 2>/dev/null || echo '?'), settle now: $(cat $SET 2>/dev/null || echo 'no knob')"
  for k in eas settle; do echo "request $k: $(cat $D/req/$k 2>/dev/null || echo '-')"; done
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 322 FAILED "$*"; echo "322: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "322: run it with sudo" >&2; exit 1; }
trap '"$here/scripts/progress" 322 FAILED "root step stopped at line $LINENO"' ERR
set -x
if [ "$mode" = --stop ]; then
  systemctl stop $U 2>/dev/null || true
  echo 0 > $EAS; echo 100 > $SET
  "$here/scripts/progress" 322 DONE "stopped: energy-aware 0, settle 100"
  set +x; state; exit 0
fi
[ "$mode" = run ] || { echo "usage: $0 [--check|--stop]" >&2; exit 2; }
[ -w $SET ] && [ -w $EAS ] || die "no settle knob: this is not the alta-up1 kernel"
id jordan >/dev/null || die "no user jordan"
"$here/scripts/progress" 322 STARTING "start $U (root watcher: /run/alta-ab/req/{eas,settle} -> energy-aware 0|1, settle 100|50|20|10|5; this boot, 8 h max)"
systemctl stop $U 2>/dev/null || true
systemctl reset-failed $U 2>/dev/null || true
rm -rf $D
install -d -o root -g root -m 0755 $D
install -d -o jordan -g jordan -m 0755 $D/req
cat $EAS > $D/req/eas; cat $SET > $D/req/settle; chown jordan:jordan $D/req/eas $D/req/settle
cat > $D/knobs <<'EOF'
#!/bin/sh
# alta-ab-knobs watcher (root step 322): whitelisted values only, regular files only. Shell builtins only, 0.5 s poll
# (one fork a poll, for sleep), so the watcher itself barely shows up in the comparisons.
R=/run/alta-ab/req
EAS=/proc/sys/kernel/sched_energy_aware
SET=/sys/module/g12a/parameters/cpu_clk_settle_us
restore() { echo 0 > $EAS; echo 100 > $SET; echo "restored: energy-aware 0, settle 100"; }
trap 'restore; exit 0' TERM INT HUP
read -r cur_e < $EAS; read -r cur_s < $SET
state() { printf 'eas=%s settle=%s\n' "$cur_e" "$cur_s" > /run/alta-ab/applied.tmp && mv -f /run/alta-ab/applied.tmp /run/alta-ab/applied; }
get() { v=; if [ -f "$R/$1" ] && [ ! -L "$R/$1" ]; then read -r v < "$R/$1" || true; fi; }
state
while :; do
  get eas
  case "$v" in 0|1) if [ "$v" != "$cur_e" ]; then echo "$v" > $EAS && cur_e=$v && echo "energy-aware=$v" && state; fi ;; esac
  get settle
  case "$v" in 100|50|20|10|5) if [ "$v" != "$cur_s" ]; then echo "$v" > $SET && cur_s=$v && echo "settle=$v" && state; fi ;; esac
  sleep 0.5
done
EOF
chmod 0644 $D/knobs
systemd-run --unit=$U --description="alta-up1 comparison knobs (root step 322)" \
  -p RuntimeMaxSec=8h \
  -p "ExecStopPost=/bin/sh -c 'echo 0 > $EAS; echo 100 > $SET'" \
  /bin/sh $D/knobs     # /run is noexec: run the script through sh
sleep 1
systemctl is-active --quiet $U || die "$U did not start"
[ -s $D/applied ] || die "$U wrote no state"
set +x
"$here/scripts/progress" 322 DONE "$U running (this boot only, 8 h max); jordan writes /run/alta-ab/req/eas and /settle. Undo: --stop or reboot"
state
echo "Done. The comparison runs can switch the two knobs now; everything goes back at --stop, after 8 h, or at reboot."
