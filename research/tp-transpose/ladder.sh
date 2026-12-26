#!/usr/bin/env bash
# ladder.sh - time Teflon's TP transpose / detranspose on their own, then the same with the TP-core split patch.
# Written CPU only, 2026-12-16. NPU rungs need Jordan's OK (per phase).
#
# Models: research/tp-transpose/make_models.py: one 1x1 CONV_2D C->C (uint8), cases 112x112x256, 224x224x64,
# 448x448x16 (all 3.2 MB) and 112x112x64; layouts plain / inplanar / outplanar / planar (a planar side has no TP job),
# so transpose = outplanar - planar and detranspose = plain - outplanar. (inplanar can't isolate the
# detranspose: Mesa drops it for input-only planar models, a layout bug; one kit rung confirms that.) Default env (no AXI SRAM, no npu_parallel, no shader ops); every invoke is checked against
# the first and against the CPU reference (npu-shader/teflon_check.py).
#
#   phase kit:   kit library e10bd44a. First rung = the known shape. A new shape's first rung is 1 invoke.
#                Each variant's first output is saved (outputs/kit-*.npy) for phase split.
#   phase split: mesa-tpsplit build (ETNA_ML_TP_SPLIT=N runs TRANSPOSE/DETRANSPOSE on N TP cores; unset = upstream).
#                Unset first (must equal the kit byte for byte), then 2 and 4 cores with 1 invoke before 10;
#                then ETNA_ML_TP_DETILE (whole-row detranspose tiles) 1 and 112 rows, and 4 cores + 1 row.
#                Every output must equal the kit's byte for byte (a transpose is an exact permutation).
#                Needs research/tp-transpose/verify_split.py PASS for the split configs first (offline).
# Every rung is one scripts/npu-attempt job; the ladder stops at the first failure or STOP.
# Usage: research/tp-transpose/ladder.sh kit|split
#        (run detached: systemd-run --user --unit=alta-tpx-ladder --collect research/tp-transpose/ladder.sh kit)
set -u
PHASE=${1:?usage: ladder.sh kit|split}
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
PY=$AI/.venv/bin/python
CHECK=$AI/npu-shader/teflon_check.py
KIT=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so
SPLIT=$AI/mesa-tpsplit/build/src/gallium/targets/teflon/libteflon.so
D=$K/research/tp-transpose
M=$D/models
O=$D/outputs
RD=$K/runs/tpx-$PHASE-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD/cache" "$O"
cd "$K" || exit 1

# live Steam processes; zombies, grep and this experiment's own scripts (their paths say tp-transpose) don't count
steam_running() { ps -eo stat=,args= | grep -i steam | grep -v -e '^Z' -e grep -e tp-transpose | grep -q .; }
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if steam_running; then echo "Steam is running: close it first (no NPU tests with Steam open)"; exit 1; fi

rung() { # LABEL LIB ENVS MODEL_STEM N [extra teflon_check args]; ENVS = "-" or "A=1,B=2"
   local label=$1 lib=$2 envs=$3 stem=$4 n=$5; shift 5
   if steam_running; then   # checked before every rung: Steam may have been opened mid-ladder
      echo "STOPPED before $label: Steam is running"
      scripts/progress tpx-$PHASE FAILED "stopped before $label: Steam started; $RD"
      exit 1
   fi
   local extra=()
   [ "$envs" != - ] && IFS=, read -r -a extra <<< "$envs"
   env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_ML_AXI_SRAM -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_TP_SPLIT \
      -u ETNA_ML_TP_DETILE ETNA_ML_DISK_CACHE_DIR="$RD/cache" "${extra[@]}" \
      scripts/npu-attempt "$label" -- $PY -I $CHECK -m $M/$stem.tflite -r $M/${stem}_reference.npz -e "$lib" \
      -n "$n" "$@" > "$RD/$label.stdout" 2>&1
   local rc=$?
   echo "== $label rc=$rc"
   grep -E 'invoke_ms_median_after_first"|all_invokes|diff_vs_cpu_max|bytes_beyond|"match"' "$RD/$label.stdout" | tr -d '\n'
   echo
   if [ $rc -ne 0 ] || [ -e runs/STOP ]; then
      echo "STOPPED at $label (see $RD/$label.stdout and PROGRESS.md)"
      scripts/progress tpx-$PHASE FAILED "stopped at $label rc=$rc; $RD"
      exit 1
   fi
}

scripts/progress tpx-$PHASE STARTING "research/tp-transpose/ladder.sh $PHASE: $RD"
case $PHASE in
kit)
   for v in plain outplanar planar; do
      rung TPX-K-112x256-$v "$KIT" - t112x112x256_$v 10 --save "$O/kit-t112x112x256_$v.npy"
   done
   for s in t224x224x64 t448x448x16 t112x112x64; do
      rung TPX-K-${s#t}-first "$KIT" - ${s}_plain 1
      for v in plain outplanar planar; do
         rung TPX-K-${s#t}-$v "$KIT" - ${s}_$v 10 --save "$O/kit-${s}_$v.npy"
      done
   done
   # layout bug check: input-only planar model; Mesa (explicit TRANSPOSE = bypass that marks NCHW) adds no
   # detranspose, so the NHWC output should hold NCHW bytes. Reference = that wrong layout; PASS confirms the bug.
   rung TPX-K-112x256-inplanar-layout "$KIT" - t112x112x256_inplanar 3 \
      --save "$O/kit-t112x112x256_inplanar.npy" -r "$M/t112x112x256_inplanar_npulayout_reference.npz"
   ;;
split)
   [ -e "$SPLIT" ] || { echo "no split build at $SPLIT"; exit 1; }
   cmp() { echo --compare "$O/kit-$1.npy"; }
   S2=ETNA_ML_TP_SPLIT=2 S4=ETNA_ML_TP_SPLIT=4 D1=ETNA_ML_TP_DETILE=1 D112=ETNA_ML_TP_DETILE=112
   rung TPS-unset-112x256-plain "$SPLIT" -   t112x112x256_plain 10 $(cmp t112x112x256_plain)
   rung TPS-2-112x256-plain-1   "$SPLIT" $S2 t112x112x256_plain 1  $(cmp t112x112x256_plain)
   rung TPS-4-112x256-plain-1   "$SPLIT" $S4 t112x112x256_plain 1  $(cmp t112x112x256_plain)
   rung TPS-4-112x256-plain     "$SPLIT" $S4 t112x112x256_plain 10 $(cmp t112x112x256_plain)
   rung TPS-2-112x256-plain     "$SPLIT" $S2 t112x112x256_plain 10 $(cmp t112x112x256_plain)
   rung TPS-4-112x256-outplanar "$SPLIT" $S4 t112x112x256_outplanar 10 $(cmp t112x112x256_outplanar)
   # whole-row detranspose tiles (plain; the transpose stays on 1 core): 1 row, a whole plane per tile, + 4 cores
   rung TPS-D1-112x256-plain-1   "$SPLIT" $D1      t112x112x256_plain 1  $(cmp t112x112x256_plain)
   rung TPS-D1-112x256-plain     "$SPLIT" $D1      t112x112x256_plain 10 $(cmp t112x112x256_plain)
   rung TPS-D112-112x256-plain-1 "$SPLIT" $D112    t112x112x256_plain 1  $(cmp t112x112x256_plain)
   rung TPS-D112-112x256-plain   "$SPLIT" $D112    t112x112x256_plain 10 $(cmp t112x112x256_plain)
   rung TPS-4D1-112x256-plain    "$SPLIT" $S4,$D1  t112x112x256_plain 10 $(cmp t112x112x256_plain)
   for s in t224x224x64 t448x448x16 t112x112x64; do
      for v in plain outplanar; do
         rung TPS-4-${s#t}-$v "$SPLIT" $S4 ${s}_$v 10 $(cmp ${s}_$v)
      done
   done
   ;;
*) echo "phase must be kit or split"; exit 2 ;;
esac
rm -rf "$RD/cache"
scripts/progress tpx-$PHASE DONE "all rungs passed: $RD"
echo "ALL PASSED: $RD"
