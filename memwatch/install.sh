#!/usr/bin/env bash
# install.sh - build memwatchd and run it as a user service (no root). Re-run after changing memwatchd.c.
#   bash ~/alta-npu/memwatch/install.sh            build, install the unit, enable and (re)start it
#   bash ~/alta-npu/memwatch/install.sh --remove   stop, disable and remove the unit (data and model are kept)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
U=$HOME/.config/systemd/user/alta-memwatch.service
APP=${XDG_DATA_HOME:-$HOME/.local/share}/applications/alta-memwatch-notifications.desktop
if [ "${1:-}" = --remove ]; then
  systemctl --user disable --now alta-memwatch.service 2>/dev/null || true
  rm -f "$U" "$APP"; systemctl --user daemon-reload
  echo "alta-memwatch removed (data in ~/Documents/AI_Projects/memwatch-data kept)"; exit 0
fi
mkdir -p "$H/bin" "${U%/*}"
gcc -O2 -Wall -Wextra -o "$H/bin/memwatchd.new" "$H/memwatchd.c" -lm
mv -f "$H/bin/memwatchd.new" "$H/bin/memwatchd"
[ -f "$H/model.txt" ] || echo "note: no model.txt yet - run: $H/memwatch.py bootstrap (risk stays 0 until then)"
install -Dm 0644 "$H/alta-memwatch-notifications.desktop" "$APP"
install -m 0644 "$H/alta-memwatch.service" "$U"
systemctl --user daemon-reload
systemctl --user enable alta-memwatch.service >/dev/null
systemctl --user restart alta-memwatch.service
sleep 3
systemctl --user is-active alta-memwatch.service
python3 "$H/memwatch.py" status || true
