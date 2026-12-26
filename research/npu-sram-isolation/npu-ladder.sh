#!/usr/bin/env bash
# npu-ladder.sh (2026-12-24): the NPU-isolation Teflon builds ON THE NPU, on the alta_sram v5 kernel (root step 314).
# Written CPU only. NEEDS JORDAN'S OK BEFORE IT RUNS. No root needed (/dev/alta-sram is jordan's).
#
# Why: the npuiso builds give etnaviv a dma-buf of exactly their own reservation instead of the whole-SRAM buffer
# (DESIGN.md). Nothing has run that on the NPU yet: the PRIME import of an alta_sram dma-buf, the NPU MMU mapping of
# it, and Teflon's tensors at their planned offsets inside it. Each rung, as in research/axi-sram-cpu/auto-ladder.sh:
# 20 invokes checked against the CPU (teflon_check.py) via npu-attempt; held rungs keep altasram_guard's pattern in the
# CPU/GPU part and read it back after (the NPU must not write there); the library must say the NPU maps its own
# reservation (never the legacy whole-SRAM buffer); reservations and exports back to 0 after. Stops at the first
# failure, STOP, missing line or kernel WARNING.
#   I1 kit npuiso 45cefc27, MobileNet (Mesa-docs 1ce11b7e), nothing held -> its own reservation, 980 KiB
#   I2 kit npuiso, MobileNet, 64 KiB held at the top                      -> 784 KiB; the guard's 64 KiB intact
#   I3 strips npuiso 0ca1ad78, hist2_n16_planar_960x540, nothing held     -> its own reservation (column split logged)
#   I4 strips npuiso, n16, 256 KiB held                                   -> its own reservation; the guard intact
#   I5 kit e10bd44a (today's default library), MobileNet, nothing held    -> unchanged on v5 (legacy whole-SRAM path)
#   Z  no NPU: reserve the whole SRAM, export it, read it: every byte 0 (v5 zeroed what the NPU programs left)
# Each guard rung starts with the zero check too (it makes the file cache give way, see guard_on).
# Etnaviv's whole-SRAM path stays on (axi_sram=Y) for I5; turning it off is the next root step, after this passes.
# Usage: systemd-run --user --unit=npuiso-npu-ladder --collect ~/alta-npu/research/npu-sram-isolation/npu-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
PY=$AI/.venv/bin/python
CHK=$AI/npu-shader/teflon_check.py
TL=src/gallium/targets/teflon
KNEW=$AI/mesa-axi-sram/build/$TL/libteflon.so.45cefc27-npuiso
SNEW=$AI/mesa-strips/build/$TL/libteflon.so.0ca1ad78-npuiso
KOLD=$AI/mesa-axi-sram/build/$TL/libteflon.so.e10bd44a-auto
MB=$AI/mesa-axi-sram/mobilenet_v1_1.0_224_quant.tflite
MBREF=$K/research/sram-limits/mobilenet_reference_grace_hopper.npz
UP=$AI/npu-upscale/models/hist2_n16_planar_960x540.tflite
UPREF=$AI/npu-upscale/models/hist2_n16_planar_reference_960x540.npz
GUARD=$K/research/axi-sram-cpu/lib/altasram_guard
ZT=$AI/alta-filecache/kernel-v2-npuiso/test/npuiso_test
MP=/sys/module/alta_sram/parameters
RD=$K/runs/npuiso-ladder-$(date +%Y%m%d-%H%M%S)
cd "$K" || exit 1

pin() { [ -f "$1" ] && [ "$(sha256sum < "$1" | cut -c1-8)" = "$2" ] || { echo "$1 is not $2"; exit 1; }; }
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
pin "$KNEW" 45cefc27; pin "$SNEW" 0ca1ad78; pin "$KOLD" e10bd44a; pin "$MB" 1ce11b7e; pin "$UP" cdf5b974
pin "$GUARD" c809da15; pin "$ZT" 0bbd1193
[ -r $MP/npu_exports ] || { echo "not the alta_sram v5 kernel (root step 314, then reboot)"; exit 1; }
[ "$(cat /sys/module/etnaviv/parameters/axi_sram)" = Y ] || { echo "etnaviv axi_sram is off: I5 needs it on"; exit 1; }
npu_idle() { [ "$(cat $MP/npu_reservations)" = 0 ] && [ "$(cat $MP/npu_exports)" = 0 ]; }
# the v2 file cache's banks (pool entries of "alta-filecache") don't count: they give way to any reservation
others() { awk '$1 == "pool" && $3 != "alta-filecache"' /sys/class/misc/alta-sram/clients | wc -l; }
idle() { [ "$(others)" = 0 ] && npu_idle; }
idle || { echo "the SRAM is in use: $(cat /sys/class/misc/alta-sram/clients)"; exit 1; }
[ -w /dev/alta-sram ] || { echo "/dev/alta-sram is not writable for $(id -un)"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
mkdir -p "$RD"
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_ML_AXI_SRAM -u ETNA_ML_AXI_SRAM_KIB -u ETNA_ML_STRIPS
       -u ETNA_ML_STRIPS_COLUMNS -u ETNA_ML_DISK_CACHE)
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
GPID=""
fail() { echo "STOPPED: $1 ($RD)"; scripts/progress npuiso-ladder FAILED "$1; $RD"; exit 1; }

# The guard must sit at the very top. ALLOC fits around the file cache's banks, so first the zero check reserves the
# whole SRAM (the file cache gives way; every byte must be 0), then the guard allocates at once; up to 3 tries.
guard_on() { local top try
  top=$(printf '+0x%x..+0x100000' $(( (1024 - $1) * 1024 )))
  for try in 1 2 3; do
    "$ZT" zero > "$RD/zero-before-$2-$try.txt" 2>&1 || fail "zero check before $2: $(cat "$RD/zero-before-$2-$try.txt")"
    "$GUARD" "$1" 600 > "$RD/guard-$2.txt" 2>&1 & GPID=$!
    for i in $(seq 50); do grep -q ready "$RD/guard-$2.txt" && break; sleep 0.1; done
    grep -q "ready, $1 KiB" "$RD/guard-$2.txt" || fail "guard for $2 failed: $(cat "$RD/guard-$2.txt")"
    grep -qF "at $top filled (readback mismatches 0)" "$RD/guard-$2.txt" && { echo "guard $2: $1 KiB at the top"; return; }
    kill -TERM "$GPID"; wait "$GPID"; GPID=""; echo "guard $2 try $try not at the top: $(head -1 "$RD/guard-$2.txt")"
  done
  fail "guard for $2 never got the top $1 KiB (the file cache kept refilling)"; }
guard_off() { kill -TERM "$GPID"; wait "$GPID"; local rc=$?; GPID=""; tail -1 "$RD/guard-$1.txt"
  [ $rc = 0 ] || fail "$1: THE NPU WROTE INTO THE CPU/GPU PART: $(tail -1 "$RD/guard-$1.txt")"; }
trap '[ -n "$GPID" ] && kill "$GPID" 2>/dev/null' EXIT

job() { # LABEL LIBRARY MODEL REFERENCE [EXPECT | !FORBID]... -- ENV...
  local label=NPUISO-$1 lib=$2 model=$3 ref=$4 rc w m e
  shift 4
  local ex=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do ex+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  "${CLEAN[@]}" ETNA_ML_AXI_SRAM=all ETNA_ML_DISK_CACHE=0 "$@" scripts/npu-attempt "$label" -- \
     "$PY" -I "$CHK" -m "$model" -r "$ref" -e "$lib" -n 20 > "$RD/$label.stdout" 2>&1
  rc=$?
  w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
  m=$(grep -oE '"match": (true|false)' "$RD/$label.stdout" | grep -oE '(true|false)$')
  grep -E 'AXI SRAM|strips: [0-9]' "$RD/$label.stdout" | sort | uniq -c
  grep -oE '"(invoke_ms_median_after_first|diff_vs_cpu_max|diff_vs_cpu_mean_worst|all_invokes_identical)": [a-z0-9.]+' \
     "$RD/$label.stdout" | tr '\n' ' '; echo
  for e in "${ex[@]}"; do
    case $e in
      !*) grep -qF -- "${e#!}" "$RD/$label.stdout" && m="unwanted: ${e#!}" ;;
      *)  grep -qF -- "$e" "$RD/$label.stdout" || m="missing: $e" ;;
    esac
  done
  for i in $(seq 20); do npu_idle && break; sleep 0.1; done	# (a guard may hold CPU/GPU space)
  echo "== $label rc=$rc match=${m:-?} kernel_warnings=$w reservations=$(cat $MP/npu_reservations) exports=$(cat $MP/npu_exports)"
  if [ "$rc" -ne 0 ] || [ "${m:-}" != true ] || [ -e runs/STOP ] || [ "$w" -ne 0 ] || [ "$(cat $MP/npu_reservations)" != 0 ] ||
     [ "$(cat $MP/npu_exports)" != 0 ]; then
     fail "stopped at $label rc=$rc match=${m:-?} kernel_warnings=$w reservations=$(cat $MP/npu_reservations) exports=$(cat $MP/npu_exports)"
  fi
}

OWN="the NPU maps its own reservation (dma-buf)"
NOT=("!legacy etnaviv buffer" "!AXI SRAM not available")
scripts/progress npuiso-ladder STARTING "research/npu-sram-isolation/npu-ladder.sh: $RD"
job I1-kit "$KNEW" "$MB" "$MBREF" "reserved all it asked for" "using 980 of 1024 KiB" "trimmed to 980 KiB" "$OWN, 980 KiB" "${NOT[@]}"
guard_on 64 I2; job I2-kit-held64 "$KNEW" "$MB" "$MBREF" "up to 960 KiB" "using 784 of 960 KiB" "$OWN, 784 KiB" "${NOT[@]}"; guard_off I2
S=(-- ETNA_ML_STRIPS=auto)
job I3-strips "$SNEW" "$UP" "$UPREF" "$OWN" "${NOT[@]}" "${S[@]}"
guard_on 256 I4; job I4-strips-held256 "$SNEW" "$UP" "$UPREF" "$OWN" "${NOT[@]}" "${S[@]}"; guard_off I4
job I5-kit-old "$KOLD" "$MB" "$MBREF" "reserved all it asked for" "using 980 of 1024 KiB" "trimmed to 980 KiB" "!$OWN"
"$ZT" zero > "$RD/Z-zero.txt" 2>&1; rc=$?; cat "$RD/Z-zero.txt"
[ $rc = 0 ] || fail "Z: $(cat "$RD/Z-zero.txt")"
scripts/progress npuiso-ladder DONE "all 5 NPU rungs + the zero check passed: $RD"
