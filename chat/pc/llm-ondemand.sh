#!/bin/bash
# llm-ondemand.sh start | stop | status | alive: the llama-server on the x86 PC, for chat/ask_pc.py and pc_worker.py.
# (qwen4-ondemand.sh until 2026-12-16, when the model became Inkling 2 Mini; Jordan: "Switch the model from qwen4 to
# inkling 2 mini".)
#
# Runs ON THE PC but lives on the board: ask_pc.py sends it over ssh each time (ssh PC 'bash -s -- start' < this
# file), so there is one copy. It starts the PC's own launcher ~/Documents/AI_Projects/llama.cpp-b13298-cuda/
# run-$MODEL.sh (port 18440, localhost only; the board reaches it with ssh -L):
#   inkling2  Inkling 2 Mini, ggml-org NVFP4 GGUF (17.6 GB), both GPUs (the default since 2026-12-16)
#   qwen4     Qwen4-35B-A3B UD-IQ4_XS (2026-12-14 .. 12-16)
# A server running the other model is restarted, like one in the other profile.
#   start [fast|long|any]   touch the idle stamp; start the server in that profile unless it already runs in it (a
#           running server in the other profile is restarted, ~15-45 s). Refuses (exit 3, "BUSY") when a GPU already
#           holds more than GPU_FREE_MIB (a game, another job) unless FORCE=1. A server started here gets a watchdog that
#           stops it after IDLE_MIN minutes without a question, so the GPUs are not held for nothing.
#             fast  64k tokens shared by 2 slots, all weights on the GPUs (pc_worker.py, ask_pc.py)
#             long  1M tokens shared by 2 slots (q8_0 KV cache); --fit moves expert weights to system RAM (whole big
#                   files). Speeds per model: chat/AGENT-PLAN.md
#           Both save slots (a processed prompt) to $SLOTS on the SSD, so a long file is read once.
#   stop    stop the server (and its watchdog). status: profile, idle time, GPU memory. alive: exit 0 if it runs.
# Env: MODEL (inkling2), PORT (18440), IDLE_MIN (30), GPU_FREE_MIB (2000), FORCE.
# Logs: ~/Documents/AI_Projects/npu-llm/runs/pc-llm/.
set -u
PORT=${PORT:-18440}
SLOTS=~/Documents/AI_Projects/qwen-worker/slots
IDLE_MIN=${IDLE_MIN:-30}
GPU_FREE_MIB=${GPU_FREE_MIB:-2000}
MODEL=${MODEL:-inkling2}
case $MODEL in *[!a-z0-9_-]*|"") echo "FAILED: bad model name $MODEL"; exit 2 ;; esac
LAUNCHER=~/Documents/AI_Projects/llama.cpp-b13298-cuda/run-$MODEL.sh
RUNS=~/Documents/AI_Projects/npu-llm/runs/pc-llm
STAMP=$RUNS/last-use
PROFILE_FILE=$RUNS/profile
MODEL_FILE=$RUNS/model
mkdir -p "$RUNS" "$SLOTS"

server_pid() { pgrep -f -- "llama-server .*--port $PORT( |\$)" | head -1; }
watch_pid() { pgrep -f -- "llm-idle-watch-$PORT" | head -1; }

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
    if [ -n "$p" ] && [ "$(cat "$MODEL_FILE" 2>/dev/null)" = "$MODEL" ]; then
      touch "$STAMP"; echo "RUNNING $p $(cat "$PROFILE_FILE" 2>/dev/null || echo fast) $MODEL"; exit 0
    fi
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
    hmodel=$(cat "$MODEL_FILE" 2>/dev/null || echo qwen4)     # no model file: started before 2026-12-16 = Qwen4
    if [ "$have" = "$want" ] && [ "$hmodel" = "$MODEL" ]; then echo "RUNNING $p $have $MODEL"; exit 0; fi
    pp=$(cat "$RUNS/prepare.pid" 2>/dev/null)          # a whole-file read (prepare.py) is running: keep the server
    if [ -n "$pp" ] && kill -0 "$pp" 2>/dev/null; then
      if [ "$hmodel" = "$MODEL" ]; then echo "RUNNING $p $have $MODEL (busy reading a long file)"; exit 0; fi
      echo "BUSY: $hmodel is reading a long file for ask_pc --whole (prepare.py pid $pp)"; exit 3
    fi
    w=$(watch_pid); [ -n "$w" ] && kill "$w"
    kill "$p"; for _ in $(seq 40); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    echo "RESTARTING $hmodel $have -> $MODEL $want"
  fi
  [ -x "$LAUNCHER" ] || { echo "FAILED: no launcher $LAUNCHER"; exit 4; }
  if [ "${FORCE:-0}" != 1 ]; then
    while IFS=', ' read -r i m; do
      if [ -n "$m" ] && [ "$m" -gt "$GPU_FREE_MIB" ]; then
        echo "BUSY: GPU $i already holds $m MiB (limit $GPU_FREE_MIB)"; exit 3
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  fi
  echo "$want" > "$PROFILE_FILE"; echo "$MODEL" > "$MODEL_FILE"
  env PORT=$PORT "${env[@]}" setsid nohup "$LAUNCHER" "${args[@]}" > "$RUNS/server.log" 2>&1 < /dev/null &
  sleep 1
  p=$(server_pid)
  if [ -z "$p" ]; then echo "FAILED:"; tail -5 "$RUNS/server.log"; exit 4; fi
  setsid nohup bash -c "$WATCH" "llm-idle-watch-$PORT" "$p" "$STAMP" "$IDLE_MIN" >> "$RUNS/watch.log" 2>&1 < /dev/null &
  echo "STARTED $p $want $MODEL (stops after $IDLE_MIN min without a question)"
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
    echo "server: pid $p, model $(cat "$MODEL_FILE" 2>/dev/null || echo qwen4), profile $(cat "$PROFILE_FILE" 2>/dev/null || echo fast), up $(ps -o etime= -p "$p" | tr -d ' ')"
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
  echo "usage: [MODEL=inkling2|qwen4] llm-ondemand.sh start [fast|long|any] | stop | status | alive | slots | rmslot NAME"; exit 2
  ;;
esac
