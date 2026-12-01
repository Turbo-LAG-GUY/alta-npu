#!/usr/bin/env bash
# 281 - display-wake-guard v2: deal with the TV screen-buffer leak instead of dropping caches.
# Jordan's OK 2026-11-28 ("You can write both"), together with step 280 (pool 512 -> 128 MiB). Run 281 first.
#
# Why: gnome-shell on the TV (mostly the login screen) sometimes keeps a set of 4 screen buffers it no longer uses
#   (8292 pages = 32.4 MiB) and frees them only when it exits. Root-side numbers in /var/log/display-wake-guard.log:
#   drivers held 476-479 of the 512 MiB pool at the failures, largest free block 3.6 MiB, ~1 GB RAM free; normal is
#   49 MiB. v1 of the guard answers every failed screen-buffer allocation with sync + drop_caches + compaction,
#   which can't free screen buffers: 3585 rounds on 2026-11-23 (01:57-18:33), the day of the 1.7B swap stall.
# What v2 does (full text in the script's header, ~/alta-npu/system/display-wake-guard):
#   - login screen holds 2 leaked sets for 30 s, or a failure while drivers hold the pool: ends ONLY the login
#     screen's session (loginctl terminate-session); gdm starts a fresh one. No login screen after 30 s and no
#     user session on the TV: restarts the display manager. At most once per 15 min; stops after 2 restarts that
#     free nothing. xrdp sessions are not on the TV seat and are never touched.
#   - your own TV session leaking: log + desktop notification, never restarted.
#   - failure while drivers hold little of the pool: compaction; cache drop at most once per 10 min.
#   - logs every 4+ MiB change of the pool, every TV power-state change and DRM device event (to find the trigger).
#   Tested offline: research/cma/test-guard.sh, 9 scenarios, 35 checks pass (fake /sys, /proc, loginctl).
# What this step changes: /usr/local/sbin/display-wake-guard (v1 saved as /var/backups/alta-281/display-wake-guard.v1),
#   a new /etc/default/display-wake-guard (settings; an existing one is kept), restarts display-wake-guard.service.
#   The unit file is unchanged. The repo copy is installed only if its sha256 matches the pin below.
# Run:    sudo bash ~/alta-npu/root-steps/281-display-guard-v2.sh          (--check: no root, show the state)
# Verify: systemctl is-active display-wake-guard                         -> active
#         grep ' start ' /var/log/display-wake-guard.log | tail -1        -> "... v2 area=reserved ..."
# Turn off only the automatic login-screen restart: RESTART_GREETER=0 in /etc/default/display-wake-guard,
#         then sudo systemctl restart display-wake-guard
# Revert: sudo bash ~/alta-npu/root-steps/281-display-guard-v2.sh --revert   (puts v1 back, restarts the service)
set -euo pipefail
SRC=/home/jordan/alta-npu/system/display-wake-guard
PIN=cc56e1c07d9b4de03896a82581ada756f427091a6c82861c271875fe88af70a1
DST=/usr/local/sbin/display-wake-guard
CONF=/etc/default/display-wake-guard
BK=/var/backups/alta-281
UNIT=display-wake-guard.service
LOG=/var/log/display-wake-guard.log
MODE=apply
case "${1:-}" in --check) MODE=check ;; --revert) MODE=revert ;; '') ;; *) echo "unknown argument: $1"; exit 2 ;; esac
die() { echo "281: $*" >&2; exit 1; }
ver() { grep -q 'display-wake-guard v2' "$1" 2>/dev/null && echo v2 || echo v1; }
sha() { sha256sum < "$1" | cut -d' ' -f1; }

echo "Installed: $DST = $(ver "$DST"), sha256 $(sha "$DST" | cut -c1-12)"
echo "Repo copy: $SRC, sha256 $(sha "$SRC" | cut -c1-12) (pin ${PIN:0:12})"
echo "Service:   $(systemctl is-active "$UNIT" 2>/dev/null || true)"
if [ -f "$CONF" ]; then echo "Settings $CONF:"; grep -vE '^\s*(#|$)' "$CONF" | sed 's/^/  /'
else echo "Settings: built-in defaults (no $CONF yet)"; fi
echo "Last log lines:"; tail -n 2 "$LOG" 2>/dev/null | cut -c1-200 | sed 's/^/  /' || true
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo (or --check)"
mkdir -p "$BK"

if [ "$MODE" = revert ]; then
  [ -f "$BK/display-wake-guard.v1" ] || die "no backup $BK/display-wake-guard.v1"
  install -m 0755 -o root -g root "$BK/display-wake-guard.v1" "$DST.alta281-new"; mv -f "$DST.alta281-new" "$DST"
  systemctl restart "$UNIT"; sleep 2
  echo "Service: $(systemctl is-active "$UNIT" || true)"
  echo "281 reverted: v1 is back ($CONF left in place; v1 ignores it)."
  exit 0
fi

[ "$(sha "$SRC")" = "$PIN" ] || die "$SRC is not the reviewed version (sha256 differs from the pin)"
bash -n "$SRC" || die "syntax check of $SRC failed"
if [ "$(ver "$DST")" = v1 ] && [ ! -f "$BK/display-wake-guard.v1" ]; then cp -a "$DST" "$BK/display-wake-guard.v1"; fi
install -m 0755 -o root -g root "$SRC" "$DST.alta281-new"; mv -f "$DST.alta281-new" "$DST"
if [ ! -f "$CONF" ]; then
  cat > "$CONF" <<'EOF'
# display-wake-guard v2 settings (Alta root step 281). After a change: sudo systemctl restart display-wake-guard
# 1 = end the login screen's session (gdm starts a fresh one) when it leaks screen buffers; 0 = log only
RESTART_GREETER=1
# act after this many leaked sets (one set = 8292 pages = 32.4 MiB, measured 2026-11-28)
LEAK_SETS=2
# at most one login-screen restart per this many seconds
RESTART_GAP_S=900
# 1 = desktop notification when your own TV session leaks (it is never restarted)
NOTIFY_USER=1
EOF
  chmod 0644 "$CONF"
fi
systemctl restart "$UNIT"; sleep 3
systemctl is-active --quiet "$UNIT" || die "service did not stay up: journalctl -u $UNIT -n 20"
grep ' start ' "$LOG" | tail -1 | cut -c1-220
echo "281 done: display-wake-guard v2 running (v1 saved in $BK)."
