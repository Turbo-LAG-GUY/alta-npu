#!/usr/bin/env bash
# Waits (at most 3 h) until no live Steam process, then runs the kit phase and, if it passes, the split phase.
# Jordan's OK 2026-12-16: "Run both phases" (kit once Steam is closed; split after the offline check, which passed).
# (Named without "steam": the first runner, run_when_steam_closed.sh, was killed at 03:47:50 while Steam was being
# closed, most likely by a kill-by-name aimed at Steam, and its own Steam check matched its own command line.)
D=/home/jordan/alta-npu/research/tp-transpose
live_steam() { ps -eo stat=,args= | grep -i steam | grep -v -e '^Z' -e grep -e tp-transpose | grep -q .; }
for i in $(seq 1 1080); do
   live_steam || break
   [ "$i" = 1080 ] && { echo "Steam still open after 3 h: nothing run"; exit 1; }
   [ $((i % 30)) = 1 ] && echo "$(date +%T) waiting for Steam to close"
   sleep 10
done
echo "Steam closed at $(date +%T); starting"
sleep 30   # let Steam's children finish exiting
live_steam && { echo "Steam came back: nothing run"; exit 1; }
"$D/ladder.sh" kit && "$D/ladder.sh" split
