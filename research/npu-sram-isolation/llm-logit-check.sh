#!/usr/bin/env bash
# llm-logit-check.sh (2026-12-25): Alta Chat's SRAM engines rebuilt from the NPU-isolation mesa-llm tree compute exactly
# what the engines in use compute. Jordan's OK 2026-12-25: "Yes rebuild the engines and run the logit comparison".
# Why: jb_prefill-sram (1024-token mode) and jb_prefill-sram-1b4c3b81 (2048/4096, k6v4 cache) link etnaviv statically
#   and, with ETNA_ML_AXI_SRAM=auto (their wrapper's default), put tensors in the 512 KiB floor through etnaviv's
#   whole-SRAM buffer without a reservation. The -npuiso builds (npu-llm/build-prefill-sram.sh, same sources, only
#   etnaviv_ml.c changed) reserve [0, top) and give the NPU only that range as a dma-buf (DESIGN.md).
# Method as npu-llm/check-prefill-sram.sh: complete prompt logits (--all) of the GPL text, Alta Chat's settings, one
#   NPU job per engine through npu-attempt; OLD and NEW logits must be byte-identical, both must place tensors in the
#   SRAM floor, NEW must say the NPU maps its own reservation. Stops at the first failure, STOP or kernel WARNING.
#   L1/L2 135M  jb_prefill-sram (OLD) / jb_prefill-sram-npuiso 49dde942 (NEW)
#   L3/L4 1.7B  the same two engines
#   L5/L6 1.7B  JB_KVQ=1: jb_prefill-sram-1b4c3b81 (OLD) / jb_prefill-sram-1b4c3b81-npuiso 88a06086 (NEW)
# Usage: systemd-run --user --unit=npuiso-llm-check --collect ~/alta-npu/research/npu-sram-isolation/llm-logit-check.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
B=$AI/npu-llm/bin
M=$AI/npu-llm/models/jb
MP=/sys/module/alta_sram/parameters
RD=$AI/npu-llm/runs/npuiso-logits-$(date +%Y%m%d-%H%M%S)
cd "$K" || exit 1
s8() { sha256sum < "$1" | cut -c1-8; }
[ -e runs/STOP ] && { echo "runs/STOP is set"; exit 1; }
[ "$(pgrep -c -i steam)" != 0 ] && { echo "Steam is running: close it first"; exit 1; }
[ "$(s8 $B/jb_prefill-sram-npuiso)" = 49dde942 ] && [ "$(s8 $B/jb_prefill-sram-1b4c3b81-npuiso)" = 88a06086 ] ||
  { echo "the -npuiso engines are not 49dde942 / 88a06086"; exit 1; }
[ -x $B/jb_prefill-sram ] && [ -x $B/jb_prefill-sram-1b4c3b81 ] || { echo "old engines missing"; exit 1; }
[ -r $MP/npu_exports ] || { echo "not the alta_sram v5 kernel"; exit 1; }
[ "$(cat /sys/module/etnaviv/parameters/axi_sram)" = Y ] || { echo "etnaviv axi_sram is off: the OLD engines need it"; exit 1; }
npu_idle() { [ "$(cat $MP/npu_reservations)" = 0 ] && [ "$(cat $MP/npu_exports)" = 0 ]; }
npu_idle || { echo "an NPU program holds SRAM: $(cat /sys/class/misc/alta-sram/clients)"; exit 1; }
pgrep -f 'jb_prefill' > /dev/null && { echo "an engine is running (Alta Chat?): close it first"; exit 1; }
mkdir -p "$RD"
SET=(ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
     ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5)
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
fail() { echo "STOPPED: $1 ($RD)" | tee -a "$RD/summary.txt"; scripts/progress npuiso-llm-check FAILED "$1; $RD"; exit 1; }

job() { # LABEL ENGINE MODEL [ENV...]
  local short=$1 label=NPUISO-$1 eng=$2 model=$3 packs aux rc w
  shift 3
  packs=$M/real-$model; [ "$model" = 1p7b ] && packs+=-split4
  aux=$M/aux-$model
  env -u ETNA_ML_AXI_SRAM "${SET[@]}" "$@" NPU_DEADLINE=900 scripts/npu-attempt "$label" -- \
    "$eng" --out "$RD/$short.logits" --npu --readout zero --all "$packs" "$aux/model.jba" "$aux/gpl3.jbp0" \
    > "$RD/$label.stdout" 2>&1
  rc=$?
  w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
  for i in $(seq 30); do npu_idle && break; sleep 0.1; done
  printf '%-34s rc=%s warnings=%s logits=%s | %s\n' "$label" "$rc" "$w" "$( [ -s "$RD/$short.logits" ] && s8 "$RD/$short.logits")" \
    "$(grep -oE 'AXI SRAM: (placed [0-9]+ of [0-9]+ intermediate tensors, using [0-9]+ of [0-9]+ KiB|the NPU maps [^,]+)' \
       "$RD/$label.stdout" | sort | uniq -c | tr -s ' ' | tr '\n' ';')" | tee -a "$RD/summary.txt"
  [ "$rc" = 0 ] && [ -s "$RD/$short.logits" ] || fail "$label rc=$rc ($(tail -n 2 "$RD/$label.stdout" | tr '\n' ' '))"
  [ "$w" = 0 ] || fail "$label: kernel WARNING"
  [ -e runs/STOP ] && fail "$label: STOP latch set"
  npu_idle || fail "$label: SRAM still held after the job"
  grep -qE 'AXI SRAM: placed [1-9][0-9]* of .*using [0-9]+ of 512 KiB' "$RD/$label.stdout" || fail "$label placed nothing in the SRAM floor"
}
same() { # OLD NEW
  cmp -s "$RD/$1.logits" "$RD/$2.logits" || fail "$2's logits differ from $1's"
  grep -qF 'the NPU maps its own reservation (dma-buf)' "$RD/NPUISO-$2.stdout" || fail "$2 did not map its own reservation"
  grep -qF 'legacy etnaviv buffer' "$RD/NPUISO-$2.stdout" && fail "$2 fell back to the whole-SRAM buffer"
  echo "$2: logits byte-identical to $1, own reservation" | tee -a "$RD/summary.txt"
}

scripts/progress npuiso-llm-check STARTING "research/npu-sram-isolation/llm-logit-check.sh: $RD"
job L1-135m-old $B/jb_prefill-sram 135m
job L2-135m-new $B/jb_prefill-sram-npuiso 135m; same L1-135m-old L2-135m-new
job L3-1p7b-old $B/jb_prefill-sram 1p7b
job L4-1p7b-new $B/jb_prefill-sram-npuiso 1p7b; same L3-1p7b-old L4-1p7b-new
job L5-1p7b-kvq-old $B/jb_prefill-sram-1b4c3b81 1p7b JB_KVQ=1
job L6-1p7b-kvq-new $B/jb_prefill-sram-1b4c3b81-npuiso 1p7b JB_KVQ=1; same L5-1p7b-kvq-old L6-1p7b-kvq-new
scripts/progress npuiso-llm-check DONE "6 jobs, 3 pairs byte-identical (135M, 1.7B, 1.7B k6v4): $RD"
echo "ALL PASS" | tee -a "$RD/summary.txt"
rm -f "$RD"/*.logits   # tens of MB each; the summary keeps their sha256
