#!/bin/bash
# 295-axi-sram-npu-claim-ladder.sh (2026-11-30) - the split-aware Teflon builds ON THE NPU, with module alta_sram v3 loaded.
# Jordan's OK: 2026-11-30 "You have my OK to run the NPU validation tests".
#
# Why: 293 proved the claim protocol against the real module with a FAKE NPU. Before kit 65725718-claim and strips
#   319b88c5-columns-claim can replace the defaults (1593e603 / 4ab532ed), both plans they make have to run on the NPU:
#   the whole-SRAM plan (pool empty, claim granted: identical to today's plans) and the share plan (pool in use: the
#   NPU stays below npu_kib = 512 KiB; for the upscaler that is 36 strips of 27 columns, a width never run on the NPU).
# What (each rung = one npu-attempt as jordan, 20 invokes checked against the CPU by teflon_check.py):
#   1. insmod module/alta_sram.ko (v3, pinned) npu_kib=512; /dev/alta-sram handed to jordan for this run
#   C1 kit-empty:     kit claim + Mesa-docs MobileNet (1ce11b7e; NOT the coral file in models/, which faults the NPU)
#                     pool empty -> claimed the whole SRAM, 980 of 1024 KiB
#   C2 kit-held:      same while altasram_guard holds the WHOLE pool (512 KiB, offset-keyed pattern) -> pool in use,
#                     492 of 512 KiB; afterwards the guard reads the pool back: any NPU write into it = FAIL
#   C3 strips-empty:  strips claim + hist2_n16_planar_960x540, ETNA_ML_STRIPS=auto, pool empty -> claim, 17 x 57 columns
#   C4 strips-held:   same with the guard -> pool in use, 36 strips of 27 columns, 512 of 512 KiB; guard must be intact
#   Every rung: npu-run rc 0, match true, the expected Teflon lines, no "ignores the alta_sram split" warning,
#   npu_claims back to 0, no kernel line. Stops at the first failure.
#   2. rmmod alta_sram (also on any early exit)
# Kernel log: npu-run already latches runs/STOP on any kernel line during a job (rc 90); this script also sets STOP on
#   an etnaviv / abort / alta_sram line between jobs (exit 90).
# Risk: low-moderate. C1 and C3 are today's NPU plans byte for byte (offline: same placements as 1593e603 / 4ab532ed);
#   C2 is MobileNet with less SRAM (more tensors in DDR); C4 is a new strip width for the column-strip code that hung
#   the NPU on 11-12 before its fixes (fixed + proven 11-22 at 57 and 107 columns). A hang is recovered by the kernel,
#   but npu-run then refuses NPU jobs until a reboot; alta-devcd-watch keeps the devcoredump.
# Run:    sudo bash ~/alta-npu/root-steps/295-axi-sram-npu-claim-ladder.sh       (--check: no root, pre-flight only)
# Revert: nothing to revert; the module is unloaded at the end and no default changes.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
AI=$HOME_J/Documents/AI_Projects
DIR=$KIT/research/axi-sram-cpu
MOD=$DIR/module/alta_sram-v3-a26a07e9.ko
PIN_MOD=a26a07e9f9b49acbdd304e63d61a5f89e9099454e212f45e782f6f75a9645fee
GUARDBIN=$DIR/lib/altasram_guard
PIN_GUARDBIN=c809da1557001c38a79347e3cf73fa12bc7909cad4b5d8430d0edd215816980b
KITLIB=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so.65725718-claim
PIN_KITLIB=65725718bdd73f14596c3d138c223839f443edb4b938f7dfbe0e0a986070ba3e
STRLIB=$AI/mesa-strips/build/src/gallium/targets/teflon/libteflon.so.319b88c5-columns-claim
PIN_STRLIB=319b88c512f8655f0c40a64f297630bc3ebdb9666714ee1593c989fa62005579
CHK=$AI/npu-shader/teflon_check.py
PIN_CHK=6ebe607ae26be0cbbc6c870ee7ecd9dbf053d209203681d112c1d1a09d94dc08
MB=$AI/mesa-axi-sram/mobilenet_v1_1.0_224_quant.tflite
PIN_MB=1ce11b7e1895e31bf14ba33f57845d16e169277058eaa85c99edecaea418666a
MBREF=$KIT/research/sram-limits/mobilenet_reference_grace_hopper.npz
PIN_MBREF=4e4d276ae0737b7431fb1fca3061a06c8650399a1e48958dde13525dd84ab397
UP=$AI/npu-upscale/models/hist2_n16_planar_960x540.tflite
PIN_UP=cdf5b97492496cae161dee1b1c1a5492b631c03cb270c4738c30e3b0a94011f3
UPREF=$AI/npu-upscale/models/hist2_n16_planar_reference_960x540.npz
PIN_UPREF=0b422bc079ddbf985f3321a091d49dba4a1d4e758323d33aef95e9e18671bfd9
PY=$AI/.venv/bin/python
NPU_KIB=512
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in --check) MODE=check ;; '') ;; *) echo "295: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "295: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
pin()  { [ -f "$1" ] && [ "$(sha "$1")" = "$2" ] || die "missing or sha256 differs from the pin: $1"; }

# ---- pre-flight ----
pin "$MOD" $PIN_MOD; pin "$GUARDBIN" $PIN_GUARDBIN; pin "$KITLIB" $PIN_KITLIB; pin "$STRLIB" $PIN_STRLIB
pin "$CHK" $PIN_CHK; pin "$MB" $PIN_MB; pin "$MBREF" $PIN_MBREF; pin "$UP" $PIN_UP; pin "$UPREF" $PIN_UPREF
[ "$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)" = "$(uname -r)" ] || die "module not built for $(uname -r)"
[ -x "$PY" ] && [ -x "$KIT/scripts/npu-attempt" ] || die "venv python or npu-attempt missing"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(cat $P/axi_sram 2>/dev/null)" = Y ] || die "etnaviv axi_sram is not Y"
[ "$(cat $P/keep_powered 2>/dev/null)" = Y ] || die "etnaviv keep_powered is not Y"
[ -z "$(tr -d '[:space:]' < $P/hw_job_clients 2>/dev/null)" ] || die "NPU clients present: $(tr '\n' ';' < $P/hw_job_clients)"
pgrep -x jb_prefill > /dev/null || pgrep -x jb_run > /dev/null && die "an NPU engine (jb_prefill / jb_run) is running"
pgrep -fx '.*/scripts/npu-(run|attempt) .*' > /dev/null && die "an npu-run / npu-attempt job is running"
pgrep -i steam > /dev/null && die "Steam is running: close it first (it can land on the NPU)"
klog -b 0 | grep -qiE 'SError|external abort|recover hung|failed to reset|mmu fault' && die "this boot already logged an NPU/bus error - reboot first"
[ -d /sys/module/alta_sram ] && die "alta_sram is already loaded (left over?): check it, then sudo rmmod alta_sram"
echo "295: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), pins OK)"
[ "$MODE" = check ] && { echo "295: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

cd "$KIT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$KIT/runs/$STAMP-AXI-NPU-CLAIM
mkdir -p "$OUT"
chown jordan:jordan "$OUT"
GPID=""
stop_guard() { # -> prints the guard's RESULT line; GRC = its exit code
  GRC=0
  if [ -n "$GPID" ]; then kill -TERM "$GPID" 2>/dev/null; wait "$GPID"; GRC=$?; GPID=""; fi
}
cleanup() {
  stop_guard
  if [ -d /sys/module/alta_sram ]; then
    for i in $(seq 50); do [ "$(cat $MP/pool_allocs)" = 0 ] && [ "$(cat $MP/npu_claims)" = 0 ] && break; sleep 0.1; done
    rmmod alta_sram && echo "295: alta_sram unloaded" || echo "295: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
  fi
  chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime)"
  echo "module $PIN_MOD guard $PIN_GUARDBIN kitlib $PIN_KITLIB strlib $PIN_STRLIB check $PIN_CHK"
  echo "mobilenet $PIN_MB ref $PIN_MBREF upscaler $PIN_UP ref $PIN_UPREF"; uname -r
  echo "hw_job_limit=$(cat $P/hw_job_limit 2>/dev/null)"; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled fault|Oops|BUG:|Kernel panic|etnaviv|ff100000\.npu|mmu fault|alta_sram.*(fail|error|warn)'
AS_J=(runuser -u jordan -- env HOME=$HOME_J XDG_RUNTIME_DIR=/run/user/1000)

check_klog() { # STAGE RC
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null && [ ! -e "$KIT/runs/STOP" ]; then
    printf '%s %s (kernel messages during the AXI SRAM NPU claim ladder, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
  fi
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    prog "axi-npu-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "295: kernel messages at stage $1 -> STOP; evidence $OUT/kernel.txt" >&2; exit 90
  fi
}
fail() { prog "axi-npu-$1" FAILED "$2; $OUT"; echo "295: STOPPED at $1: $2" >&2; exit "${3:-1}"; }

start_guard() { # LABEL
  setpriv --reuid=jordan --regid=jordan --init-groups "$GUARDBIN" $NPU_KIB 600 > "$OUT/guard-$1.txt" 2>&1 &
  GPID=$!
  for i in $(seq 50); do grep -q "ready" "$OUT/guard-$1.txt" && break; sleep 0.1; done
  grep -q "ready, $NPU_KIB KiB" "$OUT/guard-$1.txt" || fail "$1" "guard not ready: $(cat "$OUT/guard-$1.txt")"
  [ "$(cat $MP/pool_used_kib)" = $NPU_KIB ] || fail "$1" "pool_used_kib=$(cat $MP/pool_used_kib), expected $NPU_KIB"
  cat "$OUT/guard-$1.txt"
}

rung() { # LABEL LIB MODEL REF EXPECT... -- ENV...
  local label=$1 lib=$2 model=$3 ref=$4 rc m e w
  shift 4
  local expects=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do expects+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  sync
  "${AS_J[@]}" ETNA_ML_AXI_SRAM=all ETNA_ML_DISK_CACHE=0 "$@" "$KIT/scripts/npu-attempt" "CLAIM-$label" -- \
     "$PY" -I "$CHK" -m "$model" -r "$ref" -e "$lib" -n 20 > "$OUT/$label.stdout" 2>&1
  rc=$?
  sleep 1
  check_klog "$label" $rc
  m=$(grep -oE '"match": (true|false)' "$OUT/$label.stdout" | grep -oE '(true|false)$')
  grep -E 'AXI SRAM|strips: [0-9]|npu-run: WARNING' "$OUT/$label.stdout"
  w=$(grep -oE '"(invoke_ms_median_after_first|diff_vs_cpu_max|diff_vs_cpu_mean_worst|all_invokes_identical)": [a-z0-9.]+' \
      "$OUT/$label.stdout" | tr '\n' ' ')
  echo "== $label rc=$rc match=${m:-?} $w"
  [ "$rc" -eq 0 ] && [ "${m:-}" = true ] || fail "$label" "npu-run rc=$rc match=${m:-?} $w" 3
  [ -e "$KIT/runs/STOP" ] && fail "$label" "runs/STOP appeared" 90
  for e in "${expects[@]}"; do grep -qF -- "$e" "$OUT/$label.stdout" || fail "$label" "Teflon line missing: $e"; done
  grep -q "ignores the alta_sram split" "$OUT/$label.stdout" && fail "$label" "npu-run split warning"
  [ "$(cat $MP/npu_claims)" = 0 ] || fail "$label" "npu_claims=$(cat $MP/npu_claims) after the job"
  RUNG_SUMMARY="$label: $w"
}

prog axi-npu-load STARTING "insmod $MOD npu_kib=$NPU_KIB; out $OUT"
sync
insmod "$MOD" npu_kib=$NPU_KIB allow_cached=0 research=0 || { prog axi-npu-load FAILED "insmod rc=$?"; exit 1; }
for i in $(seq 50); do [ -c /dev/alta-sram ] && break; sleep 0.1; done
[ -c /dev/alta-sram ] || fail load "/dev/alta-sram did not appear"
chown jordan:jordan /dev/alta-sram
sleep 1
check_klog load 0
prog axi-npu-load DONE "$(klog --after-cursor "$CURSOR" | grep -o 'alta_sram: v3.*' | head -1)"

S=()
rung C1-kit-empty "$KITLIB" "$MB" "$MBREF" "claimed the whole SRAM" "using 980 of 1024 KiB"
S+=("$RUNG_SUMMARY")
start_guard C2-kit-held
rung C2-kit-held "$KITLIB" "$MB" "$MBREF" "pool in use" "using 492 of 512 KiB"
stop_guard; cat "$OUT/guard-C2-kit-held.txt" | tail -1
[ "$GRC" = 0 ] && grep -q "RESULT guard ok" "$OUT/guard-C2-kit-held.txt" || fail C2-kit-held "POOL CHANGED: $(tail -1 "$OUT/guard-C2-kit-held.txt")"
S+=("$RUNG_SUMMARY guard ok")
rung C3-strips-empty "$STRLIB" "$UP" "$UPREF" "claimed the whole SRAM" "17 strips of 57 columns" "of 1024 KiB" -- ETNA_ML_STRIPS=auto
S+=("$RUNG_SUMMARY")
start_guard C4-strips-held
rung C4-strips-held "$STRLIB" "$UP" "$UPREF" "pool in use" "36 strips of 27 columns" "using 512 of 512 KiB" -- ETNA_ML_STRIPS=auto
stop_guard; cat "$OUT/guard-C4-strips-held.txt" | tail -1
[ "$GRC" = 0 ] && grep -q "RESULT guard ok" "$OUT/guard-C4-strips-held.txt" || fail C4-strips-held "POOL CHANGED: $(tail -1 "$OUT/guard-C4-strips-held.txt")"
S+=("$RUNG_SUMMARY guard ok")
check_klog end 0
printf '%s\n' "${S[@]}" > "$OUT/summary.txt"
prog axi-npu-claim-ladder DONE "all 4 rungs PASS ($OUT): $(tr '\n' '|' < "$OUT/summary.txt")"
echo "295: all 4 rungs PASS"
