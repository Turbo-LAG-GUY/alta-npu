#!/bin/bash
# 296-axi-sram-auto-split-test.sh (2026-11-30) - module alta_sram v4 (automatic split + per-process accounting) and the
# split-aware Teflon builds, WITHOUT the NPU (Teflon runs against the fake NPU, as 293).
# Jordan, 2026-11-30: "you can play around with dynamic SRAM allocation per process" + "make that automatic".
#
# v4: CPU/GPU allocations come from the top down (never below npu_kib = the NPU floor, never inside an NPU
#   reservation); NPU programs reserve from the bottom up (ALTA_SRAM_IOC_NPU_RESERVE: min(want, lowest CPU/GPU
#   allocation)) and the new Teflon builds (kit e10bd44a-auto, strips 63d07d5a-columns-auto) reserve everything, plan,
#   then trim to what the plan uses. /sys/class/misc/alta-sram/clients lists who holds what; proc_max_kib caps one
#   process. The v3 claim (today's default Teflon, 65725718 / 319b88c5) keeps working.
# Stages (stop at the first failure):
#   load            insmod module/alta_sram-v4-040359f3.ko npu_kib=512; /dev/alta-sram handed to jordan for this run
#   alloc           altasram_test v4 T1-T21 (v3 checks + top-down, reserve/trim/grow/floor, claim on v4, clients)
#   alloc-cached    same with allow_cached=1 (T10, T14)
#   limit           proc_max_kib=128: T22 (EDQUOT, another process has its own 128 KiB)
#   v3-test         the v3 test binary (f5808b5c) against v4: v3 behaviour unchanged
#   claim-kit / claim-strips-held   today's DEFAULT claim libraries on v4: same strings as 293
#   auto-*          the automatic builds: pool empty, then with altasram_guard holding 64 / 256 / 384 / 512 KiB at
#                   the top: reservation = what's free below it, plan to fit, trim; while the Teflon process is still
#                   alive it allocates exactly the space left above its trimmed reservation (ALIVE_ALLOC_KIB); at 512
#                   the plan fits the floor, so the reservation is dropped (the floor is always the NPU's)
#   gpu             vk_sram_bench on v4 (mmap + dma-buf export unchanged)
#   rmmod alta_sram (also on any early exit)
# Kernel log: etnaviv / abort / SError / Oops / alta_sram warning -> runs/STOP (exit 90); panfrost fault -> exit 91.
# Risk: low. No NPU job. New kernel code: a bitmap allocator and a sysfs listing in place of genalloc.
# Run:    sudo bash ~/alta-npu/root-steps/296-axi-sram-auto-split-test.sh       (--check: no root, pre-flight only)
# Revert: nothing to revert; the module is unloaded at the end.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
AI=$HOME_J/Documents/AI_Projects
DIR=$KIT/research/axi-sram-cpu
TT=src/gallium/targets/teflon
MOD=$DIR/module/alta_sram-v4-040359f3.ko
PIN_MOD=040359f3e8f4d5077c1e2d5fba21af80bcd7f104ec75b74ba4665f9610d74265
TEST=$DIR/lib/altasram_test-v4
PIN_TEST=ac0042cbb1d506e21f7d25c4a57495d328506f0a613b4be1016b1978cd44549f
TEST3=$DIR/lib/altasram_test-v3
PIN_TEST3=f5808b5cd7a5bede75e260bc420108df1162c32eb4a54dc9aa12e2acf4d9181a
GUARDBIN=$DIR/lib/altasram_guard
PIN_GUARDBIN=c809da1557001c38a79347e3cf73fa12bc7909cad4b5d8430d0edd215816980b
CHK=$DIR/teflon_claim_check.sh
PIN_CHK=54e46eba46ac01e4eaf9301d61c64ee7bcf191a40be980b6ccbec5a0262a6552
ACHK=$DIR/teflon_auto_check.sh
PIN_ACHK=988754fd20e5899b11264d97b3e055752416cb11c060e0b5116c88548734ad90
KITLIB=$AI/mesa-axi-sram/build/$TT/libteflon.so.65725718-claim
PIN_KITLIB=65725718bdd73f14596c3d138c223839f443edb4b938f7dfbe0e0a986070ba3e
STRLIB=$AI/mesa-strips/build/$TT/libteflon.so.319b88c5-columns-claim
PIN_STRLIB=319b88c512f8655f0c40a64f297630bc3ebdb9666714ee1593c989fa62005579
AKITLIB=$AI/mesa-axi-sram/build/$TT/libteflon.so.e10bd44a-auto
PIN_AKITLIB=e10bd44ab9dd77955f400bc671b46ccf79d0f72a3d356fa04937ad247cf944d7
ASTRLIB=$AI/mesa-strips/build/$TT/libteflon.so.63d07d5a-columns-auto
PIN_ASTRLIB=63d07d5a1d42f990721c922ede847d9b2d357099eb6376c79481b4dc9b6c91f8
BENCH=$DIR/gpu/vk_sram_bench
PIN_BENCH=429793fb7f8dadb6fcb79bd170233b9fa61e25a8d0dea31d6d8a9c65d016e400
MB=$AI/mesa-axi-sram/mobilenet_v1_1.0_224_quant.tflite
PIN_MB=1ce11b7e1895e31bf14ba33f57845d16e169277058eaa85c99edecaea418666a
UP=$AI/npu-upscale/models/hist2_n16_planar_960x540.tflite
PIN_UP=cdf5b97492496cae161dee1b1c1a5492b631c03cb270c4738c30e3b0a94011f3
GUARD=$AI/npu-upscale/gpu-speed/build/no-npu-guard.so
VKICD=/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json
NPU_KIB=512
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in --check) MODE=check ;; '') ;; *) echo "296: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "296: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
pin()  { [ -f "$1" ] && [ "$(sha "$1")" = "$2" ] || die "missing or sha256 differs from the pin: $1"; }

# ---- pre-flight ----
pin "$MOD" $PIN_MOD; pin "$TEST" $PIN_TEST; pin "$TEST3" $PIN_TEST3; pin "$GUARDBIN" $PIN_GUARDBIN
pin "$CHK" $PIN_CHK; pin "$ACHK" $PIN_ACHK; pin "$KITLIB" $PIN_KITLIB; pin "$STRLIB" $PIN_STRLIB
pin "$AKITLIB" $PIN_AKITLIB; pin "$ASTRLIB" $PIN_ASTRLIB; pin "$BENCH" $PIN_BENCH; pin "$MB" $PIN_MB; pin "$UP" $PIN_UP
[ "$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)" = "$(uname -r)" ] || die "module not built for $(uname -r)"
[ -f "$GUARD" ] && [ -f "$VKICD" ] || die "NPU guard or panvk ICD missing"
command -v bwrap > /dev/null || die "bwrap missing"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
pgrep -x steam > /dev/null && die "Steam is running: close it first"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
[ -d /sys/module/alta_sram ] && die "alta_sram is already loaded (left over?): check it, then sudo rmmod alta_sram"
echo "296: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), pins OK)"
[ "$MODE" = check ] && { echo "296: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$KIT/runs/$STAMP-AXI-AUTO
mkdir -p "$OUT"
chown jordan:jordan "$OUT"
GPID=""
stop_guard() { GRC=0; if [ -n "$GPID" ]; then kill -TERM "$GPID" 2>/dev/null; wait "$GPID"; GRC=$?; GPID=""; fi; }
cleanup() {
  stop_guard
  if [ -d /sys/module/alta_sram ]; then
    echo 0 > $MP/allow_cached 2>/dev/null; echo 0 > $MP/proc_max_kib 2>/dev/null
    for i in $(seq 50); do [ "$(cat $MP/pool_allocs)" = 0 ] && [ "$(cat $MP/npu_reservations)" = 0 ] && break; sleep 0.1; done
    rmmod alta_sram && echo "296: alta_sram unloaded" || echo "296: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
  fi
  chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime)"
  echo "module $PIN_MOD test $PIN_TEST test3 $PIN_TEST3 guard $PIN_GUARDBIN chk $PIN_CHK achk $PIN_ACHK"
  echo "kitlib $PIN_KITLIB strlib $PIN_STRLIB akitlib $PIN_AKITLIB astrlib $PIN_ASTRLIB bench $PIN_BENCH"; uname -r; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled fault|Oops|BUG:|WARNING:|Kernel panic|etnaviv|ff100000\.npu|mmu fault|alta_sram.*(fail|error|warn)'
GPUBAD='panfrost.*(fault|timeout|error|reset)|gpu sched timeout'
AS_J=(runuser -u jordan --)
VKENV=(LD_PRELOAD="$GUARD" PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 VK_DRIVER_FILES="$VKICD" VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1)

check_klog() {
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    printf '%s %s (kernel messages during the AXI SRAM automatic-split test, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
    prog "axi-auto-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "296: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt" >&2; exit 90
  fi
  if grep -qiE "$GPUBAD" "$OUT/kernel.txt" 2>/dev/null; then
    prog "axi-auto-$1" FAILED "rc=$2, GPU fault/timeout (no NPU STOP): $(grep -iE "$GPUBAD" "$OUT/kernel.txt" | head -1)"
    echo "296: GPU fault / timeout during stage $1" >&2; exit 91
  fi
}
fail() { prog "axi-auto-$1" FAILED "$2; $OUT"; echo "296: STOPPED at $1: $2" >&2; exit "${3:-1}"; }
npu0() { # the Teflon process is gone: no reservation may outlive it
  for i in $(seq 20); do [ "$(cat $MP/npu_reservations)" = 0 ] && break; sleep 0.1; done
  [ "$(cat $MP/npu_reservations)" = 0 ] && [ "$(cat $MP/npu_claims)" = 0 ] || fail "$1" "npu_reservations=$(cat $MP/npu_reservations) npu_claims=$(cat $MP/npu_claims) after the Teflon run"
}
stage() {
  local name=$1; shift
  prog "axi-auto-$name" STARTING "AXI SRAM automatic-split test stage $name; out $OUT"
  sync
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sleep 0.5
  check_klog "$name" $rc
  cat "$OUT/$name.txt"
  [ $rc -eq 0 ] || fail "$name" "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -2 | tr '\n' ' ')" $rc
  prog "axi-auto-$name" DONE "$(grep -E 'RESULT|alive pool' "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
}
start_guard() { # LABEL KIB
  setpriv --reuid=jordan --regid=jordan --init-groups "$GUARDBIN" "$2" 600 > "$OUT/guard-$1.txt" 2>&1 &
  GPID=$!
  for i in $(seq 50); do grep -q "ready" "$OUT/guard-$1.txt" && break; sleep 0.1; done
  grep -q "ready, $2 KiB at +0x$(printf '%x' $(( (1024 - $2) * 1024 )))" "$OUT/guard-$1.txt" || fail "$1" "guard not ready at the top: $(cat "$OUT/guard-$1.txt")"
  cat "$OUT/guard-$1.txt"
}
end_guard() { # LABEL
  stop_guard; tail -1 "$OUT/guard-$1.txt"
  [ "$GRC" = 0 ] && grep -q "RESULT guard ok" "$OUT/guard-$1.txt" || fail "$1" "guard: $(tail -1 "$OUT/guard-$1.txt")"
}

prog axi-auto-load STARTING "insmod $MOD npu_kib=$NPU_KIB; out $OUT"
sync
insmod "$MOD" npu_kib=$NPU_KIB allow_cached=0 research=0 proc_max_kib=0 || { prog axi-auto-load FAILED "insmod rc=$?"; exit 1; }
for i in $(seq 50); do [ -c /dev/alta-sram ] && break; sleep 0.1; done
[ -c /dev/alta-sram ] || fail load "/dev/alta-sram did not appear"
chown jordan:jordan /dev/alta-sram
sleep 1
check_klog load 0
prog axi-auto-load DONE "$(klog --after-cursor "$CURSOR" | grep -o 'alta_sram: v4.*' | head -1)"

stage alloc "${AS_J[@]}" "$TEST" $NPU_KIB
echo 1 > $MP/allow_cached
stage alloc-cached "${AS_J[@]}" "$TEST" $NPU_KIB cached
echo 0 > $MP/allow_cached
echo 128 > $MP/proc_max_kib
stage limit "${AS_J[@]}" "$TEST" $NPU_KIB limit
echo 0 > $MP/proc_max_kib
stage v3-test "${AS_J[@]}" "$TEST3" $NPU_KIB

# today's default (claim) libraries on v4
stage claim-kit "${AS_J[@]}" "$CHK" "$OUT" claim-kit "$KITLIB" "$MB" "claimed the whole SRAM" "using 980 of 1024 KiB" -- ETNA_ML_AXI_SRAM=all
npu0 claim-kit
start_guard claim-strips-held 64
stage claim-strips-held "${AS_J[@]}" "$CHK" "$OUT" claim-strips-held "$STRLIB" "$UP" "pool in use" "36 strips of 27 columns" "of 512 KiB" -- ETNA_ML_AXI_SRAM=all ETNA_ML_STRIPS=auto
npu0 claim-strips-held
end_guard claim-strips-held

# the automatic builds
A=(ETNA_ML_AXI_SRAM=all)
S=(ETNA_ML_AXI_SRAM=all ETNA_ML_STRIPS=auto)
stage auto-kit-empty "${AS_J[@]}" "$ACHK" "$OUT" auto-kit-empty "$AKITLIB" "$MB" "reserved all it asked for, up to 1024 KiB" \
  "using 980 of 1024 KiB" "trimmed to 980 KiB" "alive npu_reserved_kib=980" "alive pool alloc 44 KiB: ok at +980 KiB" -- "${A[@]}" ALIVE_ALLOC_KIB=44
npu0 auto-kit-empty
stage auto-strips-empty "${AS_J[@]}" "$ACHK" "$OUT" auto-strips-empty "$ASTRLIB" "$UP" "reserved all it asked for, up to 1024 KiB" \
  "17 strips of 57 columns" "using 1016 of 1024 KiB" "trimmed to 1016 KiB" "alive npu_reserved_kib=1016" "alive pool alloc 8 KiB: ok at +1016 KiB" -- "${S[@]}" ALIVE_ALLOC_KIB=8
npu0 auto-strips-empty
start_guard auto-kit-hold64 64
stage auto-kit-hold64 "${AS_J[@]}" "$ACHK" "$OUT" auto-kit-hold64 "$AKITLIB" "$MB" "reserved up to the CPU/GPU allocations, up to 960 KiB" \
  "using 784 of 960 KiB" "trimmed to 784 KiB" "alive npu_reserved_kib=784" "alive pool alloc 176 KiB: ok at +784 KiB" -- "${A[@]}" ALIVE_ALLOC_KIB=176
npu0 auto-kit-hold64
stage auto-strips-hold64 "${AS_J[@]}" "$ACHK" "$OUT" auto-strips-hold64 "$ASTRLIB" "$UP" "up to 960 KiB" \
  "19 strips of 51 columns" "using 916 of 960 KiB" "trimmed to 916 KiB" "alive pool alloc 44 KiB: ok at +916 KiB" -- "${S[@]}" ALIVE_ALLOC_KIB=44
npu0 auto-strips-hold64
end_guard auto-kit-hold64
start_guard auto-strips-hold256 256
stage auto-strips-hold256 "${AS_J[@]}" "$ACHK" "$OUT" auto-strips-hold256 "$ASTRLIB" "$UP" "up to 768 KiB" \
  "23 strips of 42 columns" "using 764 of 768 KiB" "trimmed to 764 KiB" "alive pool alloc 4 KiB: ok at +764 KiB" -- "${S[@]}" ALIVE_ALLOC_KIB=4
npu0 auto-strips-hold256
end_guard auto-strips-hold256
start_guard auto-strips-hold384 384
stage auto-strips-hold384 "${AS_J[@]}" "$ACHK" "$OUT" auto-strips-hold384 "$ASTRLIB" "$UP" "up to 640 KiB" \
  "29 strips of 34 columns" "using 628 of 640 KiB" "trimmed to 628 KiB" "alive pool alloc 12 KiB: ok at +628 KiB" -- "${S[@]}" ALIVE_ALLOC_KIB=12
npu0 auto-strips-hold384
end_guard auto-strips-hold384
start_guard auto-strips-hold512 512
stage auto-strips-hold512 "${AS_J[@]}" "$ACHK" "$OUT" auto-strips-hold512 "$ASTRLIB" "$UP" "up to 512 KiB" \
  "36 strips of 27 columns" "using 512 of 512 KiB" "alive npu_reserved_kib=0" "alive pool alloc 4 KiB: ENOSPC" -- "${S[@]}" ALIVE_ALLOC_KIB=4
npu0 auto-strips-hold512
end_guard auto-strips-hold512
[ "$(cat $MP/pool_used_kib)" = 0 ] || fail end "pool_used_kib=$(cat $MP/pool_used_kib) after the guards"

stage gpu "${AS_J[@]}" env "${VKENV[@]}" "$BENCH" --kib $NPU_KIB
check_klog end 0
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
prog axi-auto-split DONE "296 all stages passed (no NPU): $OUT"
echo "296: all stages passed: $OUT"
