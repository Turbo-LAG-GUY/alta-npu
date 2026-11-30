#!/usr/bin/env bash
# 293 - test the AXI SRAM sharing rules end to end WITHOUT the NPU: module alta_sram v3 (NPU claim + flush on free),
# the split-aware Teflon builds, and the GPU path once more. Loads the module for the test, unloads it. Installs nothing.
# Written 2026-11-30 for Jordan's "Let's do 1 & 2" (1 = make the SRAM pool safe to keep loaded).
#
# Why: until now an NPU job with ETNA_ML_AXI_SRAM could overwrite the CPU/GPU pool. v3 + the Teflon builds of
#   2026-11-30 (kit libteflon.so.65725718-claim, strips libteflon.so.319b88c5-columns-claim) fix that: Teflon asks the
#   module for the whole SRAM (granted only while the pool is empty; the pool then refuses allocations), else keeps its
#   tensors below npu_kib. Offline (fake /sys/module, no device) the no-module and refused paths are proven; the GRANTED
#   path needs the real module, hence this step.
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE per stage; NPU lock held; Teflon runs only
#   against the fake NPU: bubblewrap, empty /dev plus /dev/alta-sram, the npu-shader shim, so no NPU job):
#   1. insmod module/alta_sram.ko (v3, pinned) npu_kib=512; /dev/alta-sram handed to jordan for this run
#   2. alloc:          altasram_test 512 (v3: + NPU claim rules T11-T13)
#   3. alloc-cached:   allow_cached=1, altasram_test 512 cached (+ T14: freeing unflushed cached data writes it back)
#   4. claim-kit:      kit Teflon + MobileNet, pool empty  -> must claim, 980 of 1024 KiB, claims back to 0 after
#   5. claim-strips:   strips Teflon + n16 upscaler, pool empty -> must claim, 17 strips of 57 columns (today's plan)
#   6. shared-strips:  same while altasram_hold keeps 64 KiB of the pool -> must stay in the share, 512 KiB, 36 x 27
#   7. gpu:            vk_sram_bench (unchanged binary) as jordan under the NPU guard, no hogs: dma-buf path on v3
#   8. rmmod alta_sram (also on any early exit)
# Kernel log: etnaviv / abort / SError / Oops line -> runs/STOP (exit 90); panfrost fault/timeout -> exit 91, no STOP.
# Risk: low. Same module code paths as 292 plus the claim counter and a cache flush through a temporary cacheable
#   kernel mapping of the SRAM (the CPU has used such mappings since 291).
# Run:    sudo bash ~/alta-npu/root-steps/293-axi-sram-claim-test.sh       (--check: no root, pre-flight only)
# Revert: nothing to revert; the module is unloaded at the end.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
AI=$HOME_J/Documents/AI_Projects
DIR=$KIT/research/axi-sram-cpu
MOD=$DIR/module/alta_sram-v3-a26a07e9.ko
PIN_MOD=a26a07e9f9b49acbdd304e63d61a5f89e9099454e212f45e782f6f75a9645fee
TEST=$DIR/lib/altasram_test-v3
PIN_TEST=f5808b5cd7a5bede75e260bc420108df1162c32eb4a54dc9aa12e2acf4d9181a
HOLD=$DIR/lib/altasram_hold
PIN_HOLD=9403dd3600d7ff8d1a41e7e0e500c55bf97820b62c1990ba7796e4e3835985a4
CHK=$DIR/teflon_claim_check.sh
PIN_CHK=54e46eba46ac01e4eaf9301d61c64ee7bcf191a40be980b6ccbec5a0262a6552
KITLIB=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so.65725718-claim
PIN_KITLIB=65725718bdd73f14596c3d138c223839f443edb4b938f7dfbe0e0a986070ba3e
STRLIB=$AI/mesa-strips/build/src/gallium/targets/teflon/libteflon.so.319b88c5-columns-claim
PIN_STRLIB=319b88c512f8655f0c40a64f297630bc3ebdb9666714ee1593c989fa62005579
BENCH=$DIR/gpu/vk_sram_bench
PIN_BENCH=429793fb7f8dadb6fcb79bd170233b9fa61e25a8d0dea31d6d8a9c65d016e400
MB=$(readlink -f $KIT/models/mobilenet_v1_1.0_224_quant.tflite)
UP=$(readlink -f $AI/npu-upscale/models/hist2_n16_planar_960x540.tflite)
GUARD=$AI/npu-upscale/gpu-speed/build/no-npu-guard.so
VKICD=/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json
NPU_KIB=512
LOCK=/run/user/1000/alta-npu.lock
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in --check) MODE=check ;; '') ;; *) echo "293: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "293: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
pin()  { [ -f "$1" ] && [ "$(sha "$1")" = "$2" ] || die "missing or sha256 differs from the pin: $1"; }

# ---- pre-flight ----
pin "$MOD" $PIN_MOD; pin "$TEST" $PIN_TEST; pin "$HOLD" $PIN_HOLD; pin "$CHK" $PIN_CHK
pin "$KITLIB" $PIN_KITLIB; pin "$STRLIB" $PIN_STRLIB; pin "$BENCH" $PIN_BENCH
[ "$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)" = "$(uname -r)" ] || die "module not built for $(uname -r)"
[ -f "$MB" ] && [ -f "$UP" ] || die "models missing: $MB $UP"
[ -f "$GUARD" ] && [ -f "$VKICD" ] || die "NPU guard or panvk ICD missing"
command -v bwrap > /dev/null || die "bwrap missing"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(cat $P/keep_powered 2>/dev/null)" = Y ] || die "etnaviv keep_powered is not Y"
[ -z "$(tr -d '[:space:]' < $P/hw_job_clients 2>/dev/null)" ] || die "NPU clients present: $(tr '\n' ';' < $P/hw_job_clients)"
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt' > /dev/null && die "an NPU program is running"
pgrep -x steam > /dev/null && die "Steam is running: close it first"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
[ -d /sys/module/alta_sram ] && die "alta_sram is already loaded (left over?): check it, then sudo rmmod alta_sram"
echo "293: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), pins OK)"
[ "$MODE" = check ] && { echo "293: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

[ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
exec 9< "$LOCK"
flock -n 9 || die "an NPU job holds $LOCK"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$KIT/runs/$STAMP-AXI-CLAIM
mkdir -p "$OUT"
chown jordan:jordan "$OUT"
HOLDPID=""
cleanup() {
  [ -n "$HOLDPID" ] && kill "$HOLDPID" 2>/dev/null && wait "$HOLDPID" 2>/dev/null
  if [ -d /sys/module/alta_sram ]; then
    echo 0 > $MP/allow_cached 2>/dev/null
    for i in $(seq 50); do [ "$(cat $MP/pool_allocs)" = 0 ] && [ "$(cat $MP/npu_claims)" = 0 ] && break; sleep 0.1; done
    rmmod alta_sram && echo "293: alta_sram unloaded" || echo "293: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
  fi
  chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime)"
  echo "module $PIN_MOD test $PIN_TEST hold $PIN_HOLD check $PIN_CHK kitlib $PIN_KITLIB strlib $PIN_STRLIB bench $PIN_BENCH"; uname -r; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled fault|Oops|BUG:|Kernel panic|etnaviv|ff100000\.npu|mmu fault|alta_sram.*(fail|error|warn)'
GPUBAD='panfrost.*(fault|timeout|error|reset)|gpu sched timeout'
AS_J=(runuser -u jordan --)
VKENV=(LD_PRELOAD="$GUARD" PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 VK_DRIVER_FILES="$VKICD" VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1)

check_klog() {
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    printf '%s %s (kernel messages during the AXI SRAM claim test, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
    prog "axi-claim-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "293: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt" >&2; exit 90
  fi
  if grep -qiE "$GPUBAD" "$OUT/kernel.txt" 2>/dev/null; then
    prog "axi-claim-$1" FAILED "rc=$2, GPU fault/timeout (no NPU STOP): $(grep -iE "$GPUBAD" "$OUT/kernel.txt" | head -1)"
    echo "293: GPU fault / timeout during stage $1" >&2; exit 91
  fi
}
claims0() { [ "$(cat $MP/npu_claims)" = 0 ] || { prog axi-claim-$1 FAILED "npu_claims=$(cat $MP/npu_claims) after the Teflon run"; exit 5; }; }
stage() {
  local name=$1; shift
  prog "axi-claim-$name" STARTING "AXI SRAM claim test stage $name; out $OUT"
  sync
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sleep 1
  check_klog "$name" $rc
  cat "$OUT/$name.txt"
  if [ $rc -ne 0 ]; then
    prog "axi-claim-$name" FAILED "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -2 | tr '\n' ' ')"
    echo "293: stage $name rc=$rc, stopped" >&2; exit $rc
  fi
  prog "axi-claim-$name" DONE "$(grep RESULT "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
}

prog axi-claim-load STARTING "insmod $MOD npu_kib=$NPU_KIB; out $OUT"
sync
insmod "$MOD" npu_kib=$NPU_KIB allow_cached=0 research=0 || { prog axi-claim-load FAILED "insmod rc=$?"; exit 1; }
for i in $(seq 50); do [ -c /dev/alta-sram ] && break; sleep 0.1; done
[ -c /dev/alta-sram ] || { prog axi-claim-load FAILED "/dev/alta-sram did not appear"; exit 1; }
chown jordan:jordan /dev/alta-sram
sleep 1
check_klog load 0
prog axi-claim-load DONE "$(head -c 200 < /dev/null)$(klog --after-cursor "$CURSOR" | grep -o 'alta_sram: v3.*' | head -1)"

stage alloc "${AS_J[@]}" "$TEST" $NPU_KIB
echo 1 > $MP/allow_cached
stage alloc-cached "${AS_J[@]}" "$TEST" $NPU_KIB cached
echo 0 > $MP/allow_cached
stage claim-kit "${AS_J[@]}" "$CHK" "$OUT" claim-kit "$KITLIB" "$MB" "claimed the whole SRAM" "using 980 of 1024 KiB" -- ETNA_ML_AXI_SRAM=all
claims0 claim-kit
stage claim-strips "${AS_J[@]}" "$CHK" "$OUT" claim-strips "$STRLIB" "$UP" "claimed the whole SRAM" "17 strips of 57 columns" "of 1024 KiB" -- ETNA_ML_AXI_SRAM=all ETNA_ML_STRIPS=auto
claims0 claim-strips
"${AS_J[@]}" "$HOLD" 64 120 > "$OUT/hold.txt" 2>&1 &
HOLDPID=$!
for i in $(seq 50); do [ "$(cat $MP/pool_used_kib)" = 64 ] && break; sleep 0.1; done
[ "$(cat $MP/pool_used_kib)" = 64 ] || { prog axi-claim-shared-strips FAILED "holder did not get 64 KiB: $(cat $OUT/hold.txt)"; exit 1; }
stage shared-strips "${AS_J[@]}" "$CHK" "$OUT" shared-strips "$STRLIB" "$UP" "pool in use" "36 strips of 27 columns" "of 512 KiB" -- ETNA_ML_AXI_SRAM=all ETNA_ML_STRIPS=auto
claims0 shared-strips
kill "$HOLDPID" 2>/dev/null; wait "$HOLDPID" 2>/dev/null; HOLDPID=""
for i in $(seq 50); do [ "$(cat $MP/pool_used_kib)" = 0 ] && break; sleep 0.1; done
stage gpu "${AS_J[@]}" env "${VKENV[@]}" "$BENCH" --kib $NPU_KIB
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
echo "293: all stages passed: $OUT"
