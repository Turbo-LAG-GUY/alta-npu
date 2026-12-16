#!/bin/bash
# qwen4-ondemand.sh start | stop | status | alive: the Qwen4 llama-server on the x86 PC, for chat/ask_pc.py.
#
# Runs ON THE PC but lives on the board: ask_pc.py sends it over ssh each time (ssh PC 'bash -s -- start' < this
# file), so there is one copy. It starts the PC's own launcher ~/Documents/AI_Projects/llama.cpp-b13298-cuda/
# run-qwen4.sh (Qwen4-35B-A3B UD-IQ4_XS on both GPUs, port 18440, localhost only; the board reaches it with ssh -L).
#   start [fast|long|any]   touch the idle stamp; start the server in that profile unless it already runs in it (a
#           running server in the other profile is restarted, ~15-45 s). Refuses (exit 3, "BUSY") when a GPU already
#           holds more than GPU_FREE_MIB (a game, another job) unless FORCE=1. A server started here gets a watchdog that
#           stops it after IDLE_MIN minutes without a question, so the GPUs are not held for nothing.
#             fast  64k tokens shared by 2 slots, all weights on the GPUs: ~84 tokens/s out (pc_worker.py, ask_pc.py)
#             long  1M tokens shared by 2 slots (q8_0 KV cache); --fit moves expert weights to system RAM, the 11 GB
#                   n-gram table is read from the SSD on demand: ~20 tokens/s out, ~300 tokens/s in (whole big files)
#           Both save slots (a processed prompt) to $SLOTS on the SSD, so a long file is read once.
#   stop    stop the server (and its watchdog). status: profile, idle time, GPU memory. alive: exit 0 if it runs.
# Env: PORT (18440), IDLE_MIN (30), GPU_FREE_MIB (2000), FORCE. Logs: ~/Documents/AI_Projects/npu-llm/runs/qwen4/.
set -u
PORT=${PORT:-18440}
SLOTS=~/Documents/AI_Projects/qwen-worker/slots
IDLE_MIN=${IDLE_MIN:-30}
GPU_FREE_MIB=${GPU_FREE_MIB:-2000}
LAUNCHER=~/Documents/AI_Projects/llama.cpp-b13298-cuda/run-qwen4.sh
RUNS=~/Documents/AI_Projects/npu-llm/runs/qwen4
STAMP=$RUNS/last-use
PROFILE_FILE=$RUNS/profile
mkdir -p "$RUNS" "$SLOTS"

server_pid() { pgrep -f -- "llama-server .*--port $PORT( |\$)" | head -1; }
watch_pid() { pgrep -f -- "qwen4-idle-watch-$PORT" | head -1; }

# the watchdog: $1 = server pid, $2 = stamp file, $3 = idle minutes
WATCH='spid=$1; stamp=$2; idle=$(( $3 * 60 ))
while kill -0 "$spid" 2>/dev/null; do
  sleep 60
  age=$(( $(date +%s) - $(stat -c %Y "$stamp" 2>/dev/null || date +%s) ))
  if [ "$age" -ge "$idle" ]; then
    kill "$spid"; echo "$(date -Is) stopped server $spid: no question for ${age} s"; exit 0
  fi
done
echo "$(date -Is) server $spid ended"'

case "${1:-status}" in
start)
  want=${2:-fast}
  if [ "$want" = any ]; then                     # any running profile will do (excerpt questions, the worker)
    p=$(server_pid)
    if [ -n "$p" ]; then touch "$STAMP"; echo "RUNNING $p $(cat "$PROFILE_FILE" 2>/dev/null || echo fast)"; exit 0; fi
    want=fast
  fi
  case $want in
    fast) env=(CTX=65536 NP=2 NGL=99); args=(-kvu --slot-save-path "$SLOTS") ;;
    long) env=(CTX=1048576 NP=2 NGL=auto)   # --no-cache-idle-slots: else a question in slot 0 clears the whole file in 1
          args=(-kvu -ctk q8_0 -ctv q8_0 --no-cache-idle-slots --slot-save-path "$SLOTS") ;;
    *) echo "FAILED: unknown profile $want"; exit 2 ;;
  esac
  touch "$STAMP"
  p=$(server_pid)
  if [ -n "$p" ]; then
    have=$(cat "$PROFILE_FILE" 2>/dev/null || echo fast)
    if [ "$have" = "$want" ]; then echo "RUNNING $p $have"; exit 0; fi
    pp=$(cat "$RUNS/prepare.pid" 2>/dev/null)          # a whole-file read (prepare.py) is running: keep the profile
    if [ -n "$pp" ] && kill -0 "$pp" 2>/dev/null; then echo "RUNNING $p $have (busy reading a long file)"; exit 0; fi
    w=$(watch_pid); [ -n "$w" ] && kill "$w"
    kill "$p"; for _ in $(seq 40); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    echo "RESTARTING $have -> $want"
  fi
  [ -x "$LAUNCHER" ] || { echo "FAILED: no launcher $LAUNCHER"; exit 4; }
  if [ "${FORCE:-0}" != 1 ]; then
    while IFS=', ' read -r i m; do
      if [ -n "$m" ] && [ "$m" -gt "$GPU_FREE_MIB" ]; then
        echo "BUSY: GPU $i already holds $m MiB (limit $GPU_FREE_MIB)"; exit 3
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  fi
  echo "$want" > "$PROFILE_FILE"
  env PORT=$PORT "${env[@]}" setsid nohup "$LAUNCHER" "${args[@]}" > "$RUNS/server.log" 2>&1 < /dev/null &
  sleep 1
  p=$(server_pid)
  if [ -z "$p" ]; then echo "FAILED:"; tail -5 "$RUNS/server.log"; exit 4; fi
  setsid nohup bash -c "$WATCH" "qwen4-idle-watch-$PORT" "$p" "$STAMP" "$IDLE_MIN" >> "$RUNS/watch.log" 2>&1 < /dev/null &
  echo "STARTED $p $want (stops after $IDLE_MIN min without a question)"
  ;;
stop)
  w=$(watch_pid); [ -n "$w" ] && kill "$w"
  p=$(server_pid)
  if [ -z "$p" ]; then echo "NOT RUNNING"; exit 0; fi
  kill "$p"
  for _ in $(seq 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$p" 2>/dev/null && { echo "STILL RUNNING $p"; exit 1; }
  echo "STOPPED $p"
  ;;
alive)
  [ -n "$(server_pid)" ]
  ;;
status)
  p=$(server_pid); w=$(watch_pid)
  if [ -n "$p" ]; then
    echo "server: pid $p, profile $(cat "$PROFILE_FILE" 2>/dev/null || echo fast), up $(ps -o etime= -p "$p" | tr -d ' ')"
    if [ -n "$w" ]; then echo "idle stop: after $(ps -o args= -p "$w" | awk '{print $NF}') min without a question"
    else echo "idle stop: off (started by hand)"; fi
  else
    echo "server: not running"
  fi
  [ -f "$STAMP" ] && echo "last question: $(( $(date +%s) - $(stat -c %Y "$STAMP") )) s ago"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | sed 's/^/gpu /'
  echo "saved contexts: $(ls "$SLOTS" | wc -l) files, $(du -sh "$SLOTS" | cut -f1) in $SLOTS; disk free $(df -h --output=avail "$SLOTS" | tail -1 | tr -d ' ')"
  ;;
slots)
  ls -l --time-style=+%s "$SLOTS" | awk 'NR>1 {print $6, $5, $7}'
  ;;
rmslot)
  case "${2:-}" in */*|""|.*) echo "bad name"; exit 2 ;; esac
  rm -f "$SLOTS/$2" && echo "removed $2"
  ;;
*)
  echo "usage: qwen4-ondemand.sh start [fast|long|any] | stop | status | alive | slots | rmslot NAME"; exit 2
  ;;
esac
