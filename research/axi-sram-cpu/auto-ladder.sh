#!/usr/bin/env bash
# auto-ladder.sh (2026-11-30): the AUTOMATIC-split Teflon builds ON THE NPU, with alta_sram v4 loaded (root step 297
# loads it at every boot). Written CPU only. NEEDS JORDAN'S OK BEFORE IT RUNS. No root needed (/dev/alta-sram is jordan's).
#
# Why: kit e10bd44a-auto / strips 63d07d5a-columns-auto reserve what nobody else holds, plan into it and trim. With an
# empty pool their plans are today's (byte-identical fake-NPU submits, root step 296); with CPU/GPU allocations at the
# top they make plans the NPU has never run: MobileNet in 960 KiB (784 used), n16 strips of 51, 42 and 34 columns
# (the claim builds only ever give 57 or 27). Each rung: 20 invokes checked against the CPU (teflon_check.py) via
# npu-attempt; held rungs keep altasram_guard's pattern in the CPU/GPU part and read it back after (NPU must not write
# there); the plan's Teflon lines must match; npu_reservations back to 0. Stops at the first failure, STOP, mismatch
# or kernel WARNING.
#   A1 kit auto, MobileNet (Mesa-docs 1ce11b7e), nothing held      -> reserve 1024, 980 used, trimmed to 980
#   A2 kit auto, MobileNet, 64 KiB held at the top                  -> reserve 960, 784 used, trimmed to 784   (new)
#   A3 strips auto, hist2_n16_planar_960x540, nothing held          -> 17 x 57 columns, trimmed to 1016
#   A4 strips auto, n16, 64 KiB held                                -> 19 x 51 columns, 916 of 960            (new)
#   A5 strips auto, n16, 256 KiB held                               -> 23 x 42 columns, 764 of 768            (new)
#   A6 strips auto, n16, 384 KiB held                               -> 29 x 34 columns, 628 of 640            (new)
# Usage: systemd-run --user --unit=alta-sram-auto-npu --collect research/axi-sram-cpu/auto-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
D=$K/research/axi-sram-cpu
PY=$AI/.venv/bin/python
CHK=$AI/npu-shader/teflon_check.py
KL=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so.e10bd44a-auto
SL=$AI/mesa-strips/build/src/gallium/targets/teflon/libteflon.so.63d07d5a-columns-auto
MB=$AI/mesa-axi-sram/mobilenet_v1_1.0_224_quant.tflite
MBREF=$K/research/sram-limits/mobilenet_reference_grace_hopper.npz
UP=$AI/npu-upscale/models/hist2_n16_planar_960x540.tflite
UPREF=$AI/npu-upscale/models/hist2_n16_planar_reference_960x540.npz
GUARD=$D/lib/altasram_guard
MP=/sys/module/alta_sram/parameters
RD=$K/runs/axi-auto-ladder-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1

pin() { [ "$(sha256sum < "$1" | cut -c1-8)" = "$2" ] || { echo "$1 is not $2"; exit 1; }; }
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
pin "$KL" e10bd44a; pin "$SL" 63d07d5a; pin "$MB" 1ce11b7e; pin "$UP" cdf5b974; pin "$GUARD" c809da15
[ "$(cat /sys/module/etnaviv/parameters/axi_sram)" = Y ] || { echo "etnaviv axi_sram is off"; exit 1; }
[ -r $MP/npu_reserved_kib ] || { echo "alta_sram v4 is not loaded (root step 297)"; exit 1; }
[ "$(cat $MP/pool_used_kib)" = 0 ] && [ "$(cat $MP/npu_reservations)" = 0 ] || { echo "the SRAM is in use: $(cat /sys/class/misc/alta-sram/clients)"; exit 1; }
[ -w /dev/alta-sram ] || { echo "/dev/alta-sram is not writable for $(id -un)"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_ML_AXI_SRAM -u ETNA_ML_AXI_SRAM_KIB -u ETNA_ML_STRIPS
       -u ETNA_ML_STRIPS_COLUMNS -u ETNA_ML_DISK_CACHE)
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
GPID=""

guard_on() { "$GUARD" "$1" 600 > "$RD/guard-$2.txt" 2>&1 & GPID=$!
  for i in $(seq 50); do grep -q ready "$RD/guard-$2.txt" && break; sleep 0.1; done
  grep -q "ready, $1 KiB" "$RD/guard-$2.txt" || { echo "guard failed: $(cat "$RD/guard-$2.txt")"; exit 1; }; }
guard_off() { kill -TERM "$GPID"; wait "$GPID"; local rc=$?; GPID=""; tail -1 "$RD/guard-$1.txt"
  [ $rc = 0 ] || { scripts/progress axi-auto-ladder FAILED "$1: POOL CHANGED $(tail -1 "$RD/guard-$1.txt"); $RD"; exit 1; }; }
trap '[ -n "$GPID" ] && kill "$GPID" 2>/dev/null' EXIT

job() { # LABEL LIBRARY MODEL REFERENCE EXPECT... -- ENV...
  local label=AUTO-$1 lib=$2 model=$3 ref=$4 rc w m e
  shift 4
  local ex=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do ex+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  "${CLEAN[@]}" ETNA_ML_AXI_SRAM=all ETNA_ML_DISK_CACHE=0 "$@" scripts/npu-attempt "$label" -- \
     "$PY" -I "$CHK" -m "$model" -r "$ref" -e "$lib" -n 20 > "$RD/$label.stdout" 2>&1
  rc=$?
  w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
  m=$(grep -oE '"match": (true|false)' "$RD/$label.stdout" | grep -oE '(true|false)$')
  grep -E 'AXI SRAM|strips: [0-9]' "$RD/$label.stdout"
  grep -oE '"(invoke_ms_median_after_first|diff_vs_cpu_max|diff_vs_cpu_mean_worst|all_invokes_identical)": [a-z0-9.]+' \
     "$RD/$label.stdout" | tr '\n' ' '; echo
  echo "== $label rc=$rc match=${m:-?} kernel_warnings=$w"
  for e in "${ex[@]}"; do grep -qF -- "$e" "$RD/$label.stdout" || { m="missing: $e"; }; done
  for i in $(seq 20); do [ "$(cat $MP/npu_reservations)" = 0 ] && break; sleep 0.1; done
  if [ "$rc" -ne 0 ] || [ "${m:-}" != true ] || [ -e runs/STOP ] || [ "$w" -ne 0 ] || [ "$(cat $MP/npu_reservations)" != 0 ]; then
     echo "STOPPED at $label (see $RD/$label.stdout and PROGRESS.md)"
     scripts/progress axi-auto-ladder FAILED "stopped at $label rc=$rc match=${m:-?} kernel_warnings=$w reservations=$(cat $MP/npu_reservations); $RD"
     exit 1
  fi
}

scripts/progress axi-auto-ladder STARTING "research/axi-sram-cpu/auto-ladder.sh: $RD"
job A1-kit-empty "$KL" "$MB" "$MBREF" "reserved all it asked for" "using 980 of 1024 KiB" "trimmed to 980 KiB"
guard_on 64 A2; job A2-kit-held64 "$KL" "$MB" "$MBREF" "up to 960 KiB" "using 784 of 960 KiB" "trimmed to 784 KiB"; guard_off A2
S=(-- ETNA_ML_STRIPS=auto)
job A3-strips-empty "$SL" "$UP" "$UPREF" "17 strips of 57 columns" "trimmed to 1016 KiB" "${S[@]}"
guard_on 64 A4; job A4-strips-held64 "$SL" "$UP" "$UPREF" "19 strips of 51 columns" "using 916 of 960 KiB" "${S[@]}"; guard_off A4
guard_on 256 A5; job A5-strips-held256 "$SL" "$UP" "$UPREF" "23 strips of 42 columns" "using 764 of 768 KiB" "${S[@]}"; guard_off A5
guard_on 384 A6; job A6-strips-held384 "$SL" "$UP" "$UPREF" "29 strips of 34 columns" "using 628 of 640 KiB" "${S[@]}"; guard_off A6
scripts/progress axi-auto-ladder DONE "all 6 rungs passed: $RD"
