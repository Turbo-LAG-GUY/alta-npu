#!/usr/bin/env bash
# lora-npu-ladder.sh (2026-12-02, planner LoRA step 5; Jordan's OK "Do 1 2 and 3"): jb_prefill 9e3f5d40 (= 20811b2f +
# the LoRA side path) on the NPU, every job through scripts/npu-attempt -> npu-run, one at a time, stops at the first
# failure, kernel WARNING or STOP.
#   L1 the pair ladder Q1-Q6 (llm/l3/pair-ladder.sh) on 9e3f5d40 WITHOUT an adapter: every hash and Q6's served ids
#      must equal this morning's 20811b2f ladder (runs/llm-glue-ladder-20261202-035447). The NPU jobs are the same.
#   L2 the 1.7B as Alta Chat starts it on the NPU (NPU_ENV + CPU_ENV + JB_HEAD8, --readout zero --pair, slots
#      1024,640) + --lora planner-qv-r8-v2.jba@1; lora/engine_check.py: the 79 planner questions on slot 1, no system
#      prompt, greedy; scored and compared with fp32 (69/79) and the simulator (67/79). The NPU work is the app's
#      usual prompt chunks; the side path is CPU-only.
# ~45 min. Usage (from ~/alta-npu): systemd-run --user --unit=alta-lora-ladder --collect \
#   --working-directory=$HOME/alta-npu $HOME/alta-npu/lora/lora-npu-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
SHA=9e3f5d40
BIN=$AI/npu-llm/bin/jb_prefill-$SHA
AD=$AI/npu-llm/models/jb/lora/planner-qv-r8-v2.jba
J=$AI/npu-llm/models/jb
cd "$K" || exit 1
[ "$(sha256sum "$BIN" | cut -c1-8)" = "$SHA" ] || { echo "$BIN is not $SHA"; exit 1; }
if [ "${SKIP_L1:-0}" != 1 ]; then
   NEWSHA=$SHA REF=runs/llm-glue-ladder-20261202-035447 NAME=llm-lora-ladder "$K/llm/l3/pair-ladder.sh" || exit 1
fi

RD=$K/runs/llm-lora-planner-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
if [ -e runs/STOP ]; then echo "runs/STOP is set"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running"; exit 1; fi
if pgrep -f 'jb_prefill.*--serve' > /dev/null; then echo "another engine is running: stop it first"; exit 1; fi
python3 memwatch/memwatch.py preflight --need-mb 2500 --pinned > "$RD/preflight.txt" 2>&1; pf=$?
cat "$RD/preflight.txt"
[ $pf -le 1 ] || { echo "memwatch: not now (danger / thrashing)"; scripts/progress lora-npu-L2 FAILED "memwatch not now"; exit 1; }
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
SK=$RD/L2.sock
scripts/progress lora-npu-L2 STARTING "1.7B --serve --lora @1 on the NPU + engine_check.py (79 questions): $RD"
env -u JB_SERVE_REF_CHUNK -u JB_MLOCK ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 \
   ETNA_ML_CACHED_COEFFS=1 ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 GOMP_SPINCOUNT=30000000 \
   JB_HEAD8=1 NPU_DEADLINE=2400 scripts/npu-attempt LORA-L2-1p7b-planner -- "$BIN" --npu --serve "$SK" \
   --slots 1024,640 --readout zero --pair --lora "$AD@1" --max-s 2100 "$J/real-1p7b-split4" "$J/aux-1p7b/model.jba" \
   > "$RD/L2-engine.stdout" 2>&1 &
SPID=$!
for _ in $(seq 1 600); do [ -S "$SK" ] && grep -q '^ready' "$SK.status" 2>/dev/null && break
   kill -0 $SPID 2>/dev/null || break; sleep 1; done
grep -h '^ready' "$SK.status" 2>/dev/null | cut -c1-500
timeout 2000 $AI/.venv/bin/python lora/engine_check.py serve "$SK" --tag qv-r8-v2-npu --quit > "$RD/L2-client.txt" 2>&1
CRC=$?
wait $SPID
SRC=$?
w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
tail -2 "$RD/L2-client.txt"
echo "== L2 server rc=$SRC client rc=$CRC kernel_warnings=$w"
if [ $SRC -ne 0 ] || [ $CRC -ne 0 ] || [ "$w" -ne 0 ] || [ -e runs/STOP ]; then
   scripts/progress lora-npu-L2 FAILED "server rc=$SRC client rc=$CRC warnings=$w; $RD"
   exit 1
fi
scripts/progress lora-npu-L2 DONE "$(grep '^{' "$RD/L2-client.txt" | tail -1); $RD"
echo "ALL PASSED: $RD"
