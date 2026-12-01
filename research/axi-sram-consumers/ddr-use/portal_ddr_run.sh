#!/usr/bin/env bash
# portal_ddr_run.sh [MAP] [REC_SECONDS] - Portal's DDR use (AXI SRAM consumers, track B follow-up, 2026-11-30).
# Jordan (remote): "can you launch it and run a demo or something?". Portal ships no demo files and timerefresh
# crashed under FEX before, so this is a scripted walk: a NEW console script portal/cfg/alta_ddr_demo.cfg loads MAP
# and walks: STEPS (env, default 60) unrolled steps of walk / turn / jump / back up / look (a finite list, no
# self-calling alias: if `wait` doesn't hold during startup a loop could spin forever). No sv_cheats, no `quit`.
# v2 (2026-11-30 18:20): v1 never saw the game (under FEX its process is named "exe": match the command line), gave
# up after 180 s (Steam's container needs ~3 min) and its waits/quit didn't hold during startup.
# The game is launched through the already running Steam client with launch ARGUMENTS only (-novid -condebug
# +exec alta_ddr_demo): npus.env, config.cfg and the video settings are not touched. The cfg file is deleted at the
# end. ddr_rec.py records DDR bandwidth per port (+ Mali counters) for the whole run; events.txt marks the phases.
# Recording: ddr_rec.py starts SETTLE s after the level has loaded (console "SV_ActivateServer") and runs REC s;
# then the game is stopped (TERM, then KILL). Hard deadline 900 s after the game starts. Needs root steps 300 + 301.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
R="$HOME/alta-npu"
P="$HOME/Documents/SteamLibrary/steamapps/common/Portal"
CFG="$P/portal/cfg/alta_ddr_demo.cfg"
LOG="$P/portal/console.log"
MAP="${1:-testchmb_a_01}"
REC="${2:-180}"
SETTLE="${SETTLE:-20}"
STEPS="${STEPS:-60}"
GAME_RE="Portal/hl2_linux -game"
OUT="$R/runs/$(date +%Y%m%d-%H%M%S)-DDR-portal-$MAP"
mkdir -p "$OUT"
ev() { printf '%s %s\n' "$(awk -v t0="$T0" '{printf "%.1f", $1 - t0}' /proc/uptime)" "$*" | tee -a "$OUT/events.txt"; }

pgrep -f "$GAME_RE" > /dev/null && { echo "Portal is already running: quit it first" >&2; exit 2; }
pgrep -f steamwebhelper > /dev/null || { echo "Steam is not running (launch goes through the running client)" >&2; exit 2; }
[ -e "$R/runs/STOP" ] && { echo "runs/STOP is set" >&2; exit 2; }
[ -d "$P/portal/cfg" ] || { echo "no Portal at $P" >&2; exit 2; }

{
  echo "// AXI SRAM consumers / DDR use, $(date -Is): scripted walk for ddr_rec.py (portal_ddr_run.sh v2)."
  echo "// Launched with +exec alta_ddr_demo, deleted by portal_ddr_run.sh afterwards. No saved cvars changed."
  echo "echo ALTA_DDR_LOADING"
  echo "map $MAP"
  for i in $(seq 1 "$STEPS"); do
    echo "+forward;wait 270;-forward;+left;wait 135;-left;+forward;wait 180;-forward;+jump;wait 9;-jump;+right;wait 210;-right"
    echo "+back;wait 120;-back;+lookup;wait 45;-lookup;+lookdown;wait 45;-lookdown;echo ALTA_DDR_STEP $i"
  done
} > "$CFG"
cp "$CFG" "$OUT/alta_ddr_demo.cfg"
log0=$(stat -c %s "$LOG" 2>/dev/null || echo 0)

"$R/scripts/progress" ddr-portal STARTING "portal_ddr_run.sh v2 $MAP: scripted walk, launch args only, ddr_rec --mali ${REC}s after load+${SETTLE}s; out $OUT"
T0=$(cut -d' ' -f1 /proc/uptime)
RECPID=""
ev "launch: snap run steam -applaunch 400 -novid -condebug +exec alta_ddr_demo"
snap run steam -applaunch 400 -novid -condebug +exec alta_ddr_demo > "$OUT/steam-launch.log" 2>&1 &

PID=""
for _ in $(seq 1 600); do PID=$(pgrep -f "$GAME_RE" | head -1); [ -n "$PID" ] && break; sleep 1; done
if [ -z "$PID" ]; then
  ev "the game did not start within 600 s (a Steam dialog waiting on :10?)"
else
  ev "game pid $PID"
  start=$(cut -d' ' -f1 /proc/uptime)
  loaded=""; steps=0; recstart=""
  up() { cut -d' ' -f1 /proc/uptime; }
  older() { awk -v n="$(up)" -v s="$1" -v d="$2" 'BEGIN{exit !(n - s > d)}'; }
  while kill -0 "$PID" 2> /dev/null; do
    cl=$(tail -c +$((log0 + 1)) "$LOG" 2> /dev/null)
    if [ -z "$loaded" ] && grep -aq "SV_ActivateServer" <<< "$cl"; then loaded=$(up); ev "level loaded (SV_ActivateServer)"; fi
    n=$(grep -ac "ALTA_DDR_STEP" <<< "$cl")
    [ "$n" -gt "$steps" ] && { steps=$n; ev "walk loops done: $n"; }
    if [ -n "$loaded" ] && [ -z "$recstart" ] && older "$loaded" "$SETTLE"; then
      python3 -I "$here/ddr_rec.py" -t "$REC" -l "portal-$MAP" --mali --chan arm arm1 gpu nna -o "$OUT" > "$OUT/ddr_rec.out" 2>&1 &
      RECPID=$!; recstart=$(up); ev "recording started (${REC} s)"
    fi
    if [ -n "$recstart" ] && ! kill -0 "$RECPID" 2> /dev/null; then
      ev "recording done: TERM the game"
      kill -TERM "$PID"; sleep 10; kill -0 "$PID" 2> /dev/null && { ev "KILL"; kill -KILL "$PID"; }
      break
    fi
    if older "$start" 900; then
      ev "deadline 900 s: TERM"
      kill -TERM "$PID"; sleep 10; kill -0 "$PID" 2> /dev/null && { ev "KILL"; kill -KILL "$PID"; }
      break
    fi
    sleep 2
  done
  ev "game exited"
fi
[ -n "$RECPID" ] && { kill -TERM "$RECPID" 2> /dev/null; wait "$RECPID"; }
rm -f "$CFG"
tail -c +$((log0 + 1)) "$LOG" > "$OUT/console.log" 2> /dev/null
cat "$OUT/ddr_rec.out"
"$R/scripts/progress" ddr-portal DONE "portal_ddr_run.sh $MAP: $(tail -1 "$OUT/events.txt"); cfg removed; out $OUT"
