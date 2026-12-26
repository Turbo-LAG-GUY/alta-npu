#!/usr/bin/env bash
# diag-ladder.sh - where do the bytes go when the TP transposes are split across cores? Plus the whole-row
# detranspose tiles that the split phase never reached. Written CPU only 2026-12-16; NEEDS Jordan's OK.
#
# Background: ladder.sh split stopped at TPS-2-112x256-plain-1 (2 TP cores): output 99.7% wrong, no kernel
# message, no hang (runs/tpx-split-20261216-035740). A 1x1 conv mixes channels, so that can't say which op broke.
# Identity models (make_identity.py: output = input exactly; CPU and offline checks pass) with probe inputs whose
# values are the channel / row / column of each byte: diag.py records 3 invokes, analyse.py decodes where every
# byte came from. Rungs record, they don't judge; the ladder stops only on an npu-run failure, kernel message or
# STOP (or Steam).
#   1 DIAG-K-out     kit, id outplanar (transpose only)          baseline: must be 100% in place
#   2 DIAG-S2-out    split lib, ETNA_ML_TP_SPLIT=2, id outplanar  is the transpose split wrong?
#   3 DIAG-S2-plain  ETNA_ML_TP_SPLIT=2, id plain                 + detranspose split
#   4 DIAG-S4-out    ETNA_ML_TP_SPLIT=4, id outplanar             the 4-core pattern
#   5-8 TPS-D1/D112-112x256-plain(-1): ETNA_ML_TP_DETILE=1 / 112 on t112x112x256_plain (1 invoke, then 10),
#       must equal the kit's output byte for byte (teflon_check --compare), as in ladder.sh split
# Usage: research/tp-transpose/diag-ladder.sh  (detached: systemd-run --user --unit=alta-tpx-diag --collect ...)
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
PY=$AI/.venv/bin/python
KIT=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so
SPLIT=$AI/mesa-tpsplit/build/src/gallium/targets/teflon/libteflon.so
D=$K/research/tp-transpose
M=$D/models
O=$D/outputs
RD=$K/runs/tpx-diag-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD/cache"
cd "$K" || exit 1
steam_running() { ps -eo stat=,args= | grep -i steam | grep -v -e '^Z' -e grep -e tp-transpose | grep -q .; }
if [ -e runs/STOP ]; then echo "runs/STOP is set"; exit 1; fi
if steam_running; then echo "Steam is running: close it first"; exit 1; fi

run() { # LABEL LIB ENVS(- or A=1,B=2) -- command...
   local label=$1 lib=$2 envs=$3; shift 4
   local extra=()
   [ "$envs" != - ] && IFS=, read -r -a extra <<< "$envs"
   if steam_running; then echo "STOPPED before $label: Steam is running"; scripts/progress tpx-diag FAILED "Steam started; $RD"; exit 1; fi
   env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_ML_AXI_SRAM -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_TP_SPLIT \
      -u ETNA_ML_TP_DETILE ETNA_ML_DISK_CACHE_DIR="$RD/cache" "${extra[@]}" \
      scripts/npu-attempt "$label" -- "$@" > "$RD/$label.stdout" 2>&1
   local rc=$?
   echo "== $label rc=$rc"
   return $rc
}
diag() { # LABEL LIB ENVS VARIANT
   run "$1" "$2" "$3" -- $PY -I $D/diag.py -m $M/id112x112x256_$4.tflite -e "$2" -o "$RD/$1.npz"
   local rc=$?
   $PY -I $D/analyse.py "$RD/$1.npz" "$4" 2>&1 | tee -a "$RD/analysis.txt"
   if [ $rc -ne 0 ] || ! [ -e "$RD/$1.npz" ] || [ -e runs/STOP ]; then
      echo "STOPPED at $1"; scripts/progress tpx-diag FAILED "stopped at $1; $RD"; exit 1
   fi
}
check() { # LABEL ENVS STEM N
   run "$1" "$SPLIT" "$2" -- $PY -I $AI/npu-shader/teflon_check.py -m $M/$3.tflite -r $M/${3}_reference.npz \
      -e "$SPLIT" -n "$4" --compare "$O/kit-$3.npy"
   local rc=$?
   grep -E 'invoke_ms_median_after_first"|bytes_beyond|"match"' "$RD/$1.stdout" | tr -d '\n'; echo
   if [ $rc -ne 0 ] || ! grep -q '"match": true' "$RD/$1.stdout" || [ -e runs/STOP ]; then
      echo "STOPPED at $1"; scripts/progress tpx-diag FAILED "stopped at $1; $RD"; exit 1
   fi
}

scripts/progress tpx-diag STARTING "research/tp-transpose/diag-ladder.sh: $RD"
diag DIAG-K-out    "$KIT"   -                  outplanar
diag DIAG-S2-out   "$SPLIT" ETNA_ML_TP_SPLIT=2 outplanar
diag DIAG-S2-plain "$SPLIT" ETNA_ML_TP_SPLIT=2 plain
diag DIAG-S4-out   "$SPLIT" ETNA_ML_TP_SPLIT=4 outplanar
check TPS-D1-112x256-plain-1   ETNA_ML_TP_DETILE=1   t112x112x256_plain 1
check TPS-D1-112x256-plain     ETNA_ML_TP_DETILE=1   t112x112x256_plain 10
check TPS-D112-112x256-plain-1 ETNA_ML_TP_DETILE=112 t112x112x256_plain 1
check TPS-D112-112x256-plain   ETNA_ML_TP_DETILE=112 t112x112x256_plain 10
rm -rf "$RD/cache"
scripts/progress tpx-diag DONE "all rungs ran: $RD"
echo "ALL RAN: $RD"
