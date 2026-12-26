#!/usr/bin/env bash
# soak-hour.sh - one long soak at one clock settle wait (Jordan 2026-12-26: "yes run the hour soak").
# Needs root step 322's knob watcher. Runs detached:
#   systemd-run --user --unit=alta-soak-hour --collect ~/alta-npu/research/clock-manager/ab-up1/soak-hour.sh [SETTLE] [SECS]
# Stops alta-clockmgr for the soak (it writes the same minimum-clock files), puts settle back to 100 and starts the
# manager again at the end. A PROGRESS.md line before and after, so a freeze is explained after the restart.
set -u
V=${1:-20}
SECS=${2:-3600}
A=$HOME/alta-npu/research/clock-manager/ab-up1
R=/run/alta-ab
PROG=$HOME/alta-npu/scripts/progress
OUT=$A/soak-$(date +%Y%m%d-%H%M%S)-settle$V
mkdir -p "$OUT"
LOG=$OUT/soak.log
done_=0
restore() {
  [ -d $R/req ] && echo 100 > $R/req/settle
  systemctl --user start alta-clockmgr
  [ $done_ = 1 ] || "$PROG" axi-sram-v3 NOTE "long soak at settle $V us stopped early (no result); settle back to 100"
}
trap 'exit 143' TERM INT
trap restore EXIT
[ -s $R/applied ] || { echo "no knob watcher (root step 322)"; exit 1; }
echo "$V" > $R/req/settle
for _ in $(seq 40); do grep -q "settle=$V\b" $R/applied && break; sleep 0.25; done
grep -q "settle=$V\b" $R/applied || { echo "settle $V not applied"; exit 1; }
systemctl --user stop alta-clockmgr
"$PROG" axi-sram-v3 NOTE "long soak STARTING at clock settle wait $V us ($SECS s, $OUT). If the board froze now, this is why; knobs reset at reboot"
python3 "$A/soak.py" --secs "$SECS" --log "$LOG" > "$OUT/result.json"
done_=1
if grep -q '"pass": true' "$OUT/result.json"; then
  "$PROG" axi-sram-v3 NOTE "long soak at settle $V us PASSED: $(python3 -c "import json;d=json.load(open('$OUT/result.json'));print(d['secs'],'s,',d['clock_changes']['A53'],'+',d['clock_changes']['A73'],'changes,',d['raises_that_changed_clock'],'loaded raises,',d['checks_ok'],'checks, 0 wrong')")"
else
  "$PROG" axi-sram-v3 NOTE "long soak at settle $V us FAILED: $OUT/result.json"
fi
