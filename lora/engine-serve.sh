#!/usr/bin/env bash
# engine-serve.sh (2026-12-02, planner LoRA step 4; board CPU only, NO NPU): the 1.7B engine on its CPU reference
# (--ref) with the planner adapter on slot 1, like Alta Chat's engine (slots 1024,640, int8 head, its CPU threads),
# then engine_check.py's questions; a watchdog stops the engine if memwatch reports thrashing for 2 minutes.
#   CHUNK=2 (default): every prompt goes through the 8-bit chunk path (JB_SERVE_REF_CHUNK=2: what the NPU computes,
#           emulated exactly), replies through the CPU decode path = the engine's real split. CHUNK=0: all decode.
# Usage: lora/engine-serve.sh BIN ADAPTER.jba TAG [engine_check.py serve options...]
set -u
BIN=$(realpath "$1"); AD=$(realpath "$2"); TAG=$3; shift 3
AI=/home/jordan/Documents/AI_Projects
J=$AI/npu-llm/models/jb
RD=$AI/npu-llm/runs/lora-engine-$TAG-$(date +%Y%m%d-%H%M%S)
SK=${XDG_RUNTIME_DIR:-/tmp}/lora-check-$TAG.sock
mkdir -p "$RD"
rm -f "$SK" "$SK.status"                          # a killed earlier run leaves "ready" behind
echo "$RD"
export OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 GOMP_SPINCOUNT=30000000 JB_HEAD8=1 JB_MLOCK=0
[ "${CHUNK:-2}" != 0 ] && export JB_SERVE_REF_CHUNK=${CHUNK:-2}
nice -n 10 "$BIN" --ref --serve "$SK" --slots 1024,640 --lora "$AD@1" --max-s 18000 "$J/real-1p7b-split4" \
  "$J/aux-1p7b/model.jba" > "$RD/engine.stdout" 2>&1 &
pid=$!
(   # watchdog: memwatch status exit 3 = thrashing; 4 checks in a row (2 min) -> stop the engine
  bad=0
  while kill -0 $pid 2>/dev/null; do
    $AI/.venv/bin/python /home/jordan/alta-npu/memwatch/memwatch.py status > /dev/null 2>&1; rc=$?
    if [ $rc = 3 ]; then bad=$((bad + 1)); else bad=0; fi
    if [ $bad -ge 4 ]; then echo "watchdog: memwatch thrashing for 2 min: engine stopped" | tee -a "$RD/VERDICT.txt"
      kill $pid; break; fi
    sleep 30
  done
) &
wd=$!
for _ in $(seq 1 1200); do [ -S "$SK" ] && grep -q '^ready' "$SK.status" 2>/dev/null && break
  kill -0 $pid 2>/dev/null || break; sleep 1; done
grep -h '^ready' "$SK.status" 2>/dev/null | cut -c1-400
$AI/.venv/bin/python /home/jordan/alta-npu/lora/engine_check.py serve "$SK" --tag "$TAG" "$@" 2>&1 | tee "$RD/client.txt"
echo "client rc=${PIPESTATUS[0]}" | tee -a "$RD/VERDICT.txt"
kill $pid 2>/dev/null; wait $pid 2>/dev/null; kill $wd 2>/dev/null
tail -3 "$RD/engine.stdout"
