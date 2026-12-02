#!/usr/bin/env bash
# 307 - let snapd register the board with the Snap Store again (2026-12-01, Jordan: install Ghidra).
# Why: `snap install ghidra` (and every install / refresh) fails with "soft-expired device authorization needs
# refresh". snapd's log: "cannot refresh soft-expired authorisation: no device serial yet". The board has no serial
# assertion (`snap model --serial`: "device not registered yet"), but snapd still holds an expired device session,
# which it can renew only with a serial. Restarting snapd (23:19) started no registration ("Initialize device"), and
# auto-refresh shows "next: n/a". Clock and network are fine (store reachable over IPv4 and IPv6).
# What it does:
#   no flag   look only: prints snapd's stored device record (session token hidden), the serial assertions and any
#             past registration attempts. Changes nothing.
#   --apply   stops snapd (socket + service), backs up /var/lib/snapd/state.json beside it, removes the stale "serial"
#             and "session-macaroon" from the device record (brand, model and the device key stay), starts snapd and
#             waits up to 3 min for a serial. Without a session, store requests go out anonymously (installs from the
#             global store work that way) until registration gives the board a new session.
# Risk: low to moderate. snapd's state file is edited while snapd is stopped; the backup restores it byte for byte.
#       Running snap apps keep running. Nothing else on the board changes.
# Run:    sudo bash ~/alta-npu/root-steps/307-snapd-reregister.sh            (look first)
#         sudo bash ~/alta-npu/root-steps/307-snapd-reregister.sh --apply    (fix)
# Revert: sudo systemctl stop snapd.socket snapd.service
#         sudo cp -a /var/lib/snapd/state.json.pre-307-<time> /var/lib/snapd/state.json
#         sudo systemctl start snapd.socket snapd.service
# Ran 2026-12-01 23:24 as "306" (number clash with 306-soc-dma-sramdiag.sh, renumbered after): DONE, board registered;
#   that run's backup is /var/lib/snapd/state.json.pre-306-20261201-232448.
# Verify: snap model --serial (a "serial:" line, no error); snap changes ("Initialize device" Done);
#         sudo snap install ghidra
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
ST=/var/lib/snapd/state.json
prog() { "$here/scripts/progress" 307 "$@" || true; }
[ "$(id -u)" -eq 0 ] || { echo "307: run it with sudo" >&2; exit 1; }
[ -r "$ST" ] || { echo "307: $ST not found" >&2; exit 1; }

show() {   # prints the device record with the session token hidden; exit 3 if there is none
python3 - "$ST" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
auth = d.get("data", {}).get("auth")
if not isinstance(auth, dict) or not isinstance(auth.get("device"), dict):
    print("device record: NOT FOUND (data.auth keys: %s)" % (sorted(auth) if isinstance(auth, dict) else auth))
    sys.exit(3)
dev = auth["device"]
print("device record:", {k: ("<hidden>" if "macaroon" in k else v) for k, v in dev.items()})
PY
}
serials() { snap known serial 2>/dev/null | grep -c '^type: serial' || true; }

if [ "${1:-}" != "--apply" ]; then
  echo "== look only (nothing is changed)"
  show || true
  echo "serial assertions: $(serials)"
  snap debug state --abs-time "$ST" 2>/dev/null | grep -i -E 'become-operational|initialize device' \
    || echo "no registration attempts in snapd's change history"
  echo "To fix: sudo bash $0 --apply"
  exit 0
fi

show || { prog FAILED "no device record in $ST; nothing changed"; echo "307: no device record, nothing changed" >&2; exit 1; }
if [ "$(serials)" -gt 0 ]; then
  echo "307: a serial assertion exists, so this is a different problem; nothing changed" >&2
  exit 1
fi
has=$(python3 - "$ST" <<'PY'
import json, sys
dev = json.load(open(sys.argv[1]))["data"]["auth"]["device"]
print(" ".join(k for k in ("serial", "session-macaroon") if dev.get(k)))
PY
)
if [ -z "$has" ]; then
  prog NOTE "snapd device record has no serial and no session: nothing to clear"
  echo "307: nothing to clear (no serial, no session); nothing changed. Send Claude the output above." >&2
  exit 1
fi

bak="$ST.pre-307-$(date +%Y%m%d-%H%M%S)"
prog STARTING "clear stale snapd device fields ($has) so the board registers again; backup $bak"
trap 'prog FAILED "stopped at line $LINENO; restore: systemctl stop snapd.socket snapd.service; cp -a $bak $ST; systemctl start snapd.socket snapd.service"; systemctl start snapd.socket snapd.service || true' ERR
systemctl stop snapd.socket snapd.service
cp -a "$ST" "$bak"
python3 - "$ST" <<'PY'
import json, os, sys
p = sys.argv[1]
d = json.load(open(p))
dev = d["data"]["auth"]["device"]
for k in ("serial", "session-macaroon"):
    dev.pop(k, None)
tmp = p + ".tmp-307"
with open(tmp, "w") as f:
    json.dump(d, f, separators=(",", ":"))
    f.flush()
    os.fsync(f.fileno())
st = os.stat(p)
os.chmod(tmp, st.st_mode & 0o7777)
os.chown(tmp, st.st_uid, st.st_gid)
os.replace(tmp, p)
PY
systemctl start snapd.socket snapd.service
trap - ERR
show

echo "snapd restarted; waiting up to 3 min for the board to register..."
for _ in $(seq 1 36); do
  snap model --serial 2>/dev/null | grep -q '^serial' && break
  sleep 5
done
snap changes 2>&1 | tail -5 || true
if snap model --serial 2>/dev/null | grep -q '^serial'; then
  prog DONE "board registered again (serial assertion present); backup $bak"
  echo "Done: the board has a serial. Now: sudo snap install ghidra"
else
  prog NOTE "stale serial/session cleared (backup $bak) but no serial after 3 min; installs should work anonymously"
  echo "No serial yet, but the stale session is gone, so installs should work. Try: sudo snap install ghidra"
  echo "If it still fails, send Claude: snap changes; journalctl -u snapd -n 30"
fi
