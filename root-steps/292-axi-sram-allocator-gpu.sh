#!/usr/bin/env bash
# 292 - AXI SRAM allocator (module alta_sram v2) + can the Mali GPU use the SRAM? Loads the module, tests the
# allocator, runs a Vulkan compute test on the SRAM, unloads the module. Installs nothing.
# Written 2026-11-30 at Jordan's request ("Let's try that gpu test next", "also let's do that CPU-side allocator").
#
# Why: steps 290/291 showed the CPU can use all 1 MiB as fast cached memory (59 ns, 92-103 ns while DDR is saturated;
#   DDR 133-884 ns). The GPU is the board's most bandwidth-hungry part, and on DDR it waits much longer than the CPU
#   (vk_sram_bench --ddr-only 2026-11-30: 438 ns for a 512 KiB buffer, 854 ns with 3 CPU DDR hogs; 64 MiB 638 / 1392).
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE per stage; NPU lock held throughout):
#   1. insmod research/axi-sram-cpu/module/alta_sram.ko (v2, sha256 pinned) npu_kib=512: pool = upper 512 KiB,
#      /dev/alta-sram handed to jordan (mode 0600) for this run only
#   2. alloc:        lib/altasram_test 512 as jordan (limits, fill, no overlap, lifetime, dma-buf export)
#   3. alloc-cached: allow_cached=1, altasram_test 512 cached, allow_cached=0
#   4. gpu:          gpu/vk_sram_bench --kib 512 --hog 2,3,4 as jordan under the NPU guard (no-npu-guard.so + panvk ICD
#      variables, as npu-upscale/gpu-speed/run.sh): the SRAM allocation exported as a dma-buf, imported into Vulkan;
#      correctness first (GPU reads what the CPU wrote, CPU reads what the GPU wrote, pointer chase vs CPU simulation),
#      then latency/bandwidth vs DDR, idle and with 3 CPU DDR hogs (~1 min)
#   5. waits for the GPU to let go of the buffer (pool_allocs 0), rmmod alta_sram (also on any early exit)
# Kernel log after each stage: an etnaviv / abort / SError / Oops line sets runs/STOP (exit 90); a new panfrost
#   fault / timeout / reset line stops the run WITHOUT the NPU latch (exit 91: GPU problem, not an NPU one).
# Risk: the Mali has never touched this address. Most likely failure = a GPU page fault or job timeout that panfrost
#   recovers from (the desktop may freeze for a few seconds); an external abort (panic) is possible but unlikely,
#   since the CPU's cached bursts already work. NPU jobs that use the SRAM must not run while the pool is in use
#   (the lock covers this run). Close Steam / games first.
# Run:    sudo bash ~/alta-npu/root-steps/292-axi-sram-allocator-gpu.sh
#         bash ~/alta-npu/root-steps/292-axi-sram-allocator-gpu.sh --check     (no root: pre-flight + pins only)
#         bash ~/alta-npu/root-steps/292-axi-sram-allocator-gpu.sh --dry-run   (no root: no module; runs the GPU bench
#             in --ddr-only mode through the same stage/log machinery; output + progress under ${TMPDIR:-/tmp})
# Revert: nothing to revert; the module is unloaded at the end (lsmod | grep alta_sram -> nothing).
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/axi-sram-cpu
MOD=$DIR/module/alta_sram-v2-abd066b6.ko   # v2 build (source alta_sram-v2.c)
PIN_MOD=abd066b6c086a3c5eddfaedab38e2283bbd379006e2e4972d21a702e35506d8c
TEST=$DIR/lib/altasram_test-v2   # v2 build (source altasram_test-v2.c)
PIN_TEST=428abf1a748367b1d0875350d8a50a63cef5d28d38d26932b142f3939e25e4c0
BENCH=$DIR/gpu/vk_sram_bench
PIN_BENCH=429793fb7f8dadb6fcb79bd170233b9fa61e25a8d0dea31d6d8a9c65d016e400
PIN_SPV=27d0395ae8bbf703ea1d54c208b4cbeba3128328b1d50f1ac1b203cb8ca0900b   # cat chase.spv read.spv write.spv
GUARD=$HOME_J/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so
VKICD=/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json
NPU_KIB=512
LOCK=/run/user/1000/alta-npu.lock
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in --check) MODE=check ;; --dry-run) MODE=dry ;; '') ;; *) echo "292: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "292: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
[ "$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)" = "$(uname -r)" ] || die "module not built for $(uname -r)"
[ -x "$TEST" ] && [ "$(sha "$TEST")" = "$PIN_TEST" ] || die "allocator test missing or sha256 differs: $TEST"
[ -x "$BENCH" ] && [ "$(sha "$BENCH")" = "$PIN_BENCH" ] || die "GPU bench missing or sha256 differs: $BENCH"
[ "$(cat $DIR/gpu/chase.spv $DIR/gpu/read.spv $DIR/gpu/write.spv | sha256sum | cut -d' ' -f1)" = "$PIN_SPV" ] || die "shader sha256 differs"
[ -f "$GUARD" ] || die "NPU guard missing: $GUARD"
[ -f "$VKICD" ] || die "panvk ICD missing: $VKICD"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(cat $P/keep_powered 2>/dev/null)" = Y ] || die "etnaviv keep_powered is not Y"
[ -z "$(tr -d '[:space:]' < $P/hw_job_clients 2>/dev/null)" ] || die "NPU clients present: $(tr '\n' ';' < $P/hw_job_clients)"
NODE=""
for d in /sys/class/drm/renderD*; do
  [ "$(basename "$(readlink -f "$d/device/driver")")" = etnaviv ] && NODE=/dev/dri/$(basename "$d")
done
[ -n "$NODE" ] || die "no etnaviv render node found"
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
pgrep -x steam > /dev/null && die "Steam is running: close it first"
HOLD=""
for f in /proc/[0-9]*/fd/*; do
  [ "$(readlink "$f" 2>/dev/null)" = "$NODE" ] && HOLD="$HOLD $(echo "$f" | cut -d/ -f3)"
done
[ -z "$HOLD" ] || die "processes hold the NPU node $NODE:$(for p in $HOLD; do printf ' %s(%s)' "$p" "$(cat /proc/$p/comm 2>/dev/null)"; done)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
[ -d /sys/module/alta_sram ] && die "alta_sram is already loaded (left over?): check it, then sudo rmmod alta_sram"
echo "292: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), NPU node $NODE idle, pins OK)"
[ "$MODE" = check ] && { echo "292: --check done, nothing touched"; exit 0; }

VKENV=(LD_PRELOAD="$GUARD" PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 VK_DRIVER_FILES="$VKICD" VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1)
if [ "$MODE" = dry ]; then
  BASE="${TMPDIR:-/tmp}"
  export ALTA_PROGRESS="$BASE/alta-292-dry-PROGRESS.md"
  AS_J=()
  echo "292: DRY RUN: no module, GPU bench --ddr-only, progress -> $ALTA_PROGRESS"
else
  [ "$(id -u)" -eq 0 ] || die "run with sudo (or --check / --dry-run)"
  BASE=$KIT/runs
  AS_J=(runuser -u jordan --)
  [ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
  exec 9< "$LOCK"
  flock -n 9 || die "an NPU job holds $LOCK"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$BASE/$STAMP-AXI-ALLOC-GPU
mkdir -p "$OUT"
[ "$MODE" = run ] && chown jordan:jordan "$OUT"
cleanup() {
  if [ "$MODE" = run ] && [ -d /sys/module/alta_sram ]; then
    echo 0 > $MP/allow_cached 2>/dev/null
    for i in $(seq 50); do [ "$(cat $MP/pool_allocs 2>/dev/null)" = 0 ] && break; sleep 0.1; done
    [ "$(cat $MP/pool_allocs 2>/dev/null)" = 0 ] || echo "292: WARNING: pool_allocs=$(cat $MP/pool_allocs) before rmmod" >&2
    rmmod alta_sram && echo "292: alta_sram unloaded" || echo "292: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
  fi
  [ "$MODE" = run ] && chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime) mode=$MODE"
  echo "module: $MOD sha256 $PIN_MOD npu_kib=$NPU_KIB"; echo "test: $TEST $PIN_TEST"; echo "bench: $BENCH $PIN_BENCH spv $PIN_SPV"
  echo "npu node: $NODE"; uname -r; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled fault|Oops|BUG:|Kernel panic|etnaviv|ff100000\.npu|mmu fault|alta_sram.*(fail|error)'
GPUBAD='panfrost.*(fault|timeout|error|reset)|gpu sched timeout'

check_klog() {   # check_klog NAME RC
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    if [ "$MODE" = run ]; then
      printf '%s %s (kernel messages during the AXI SRAM allocator/GPU test, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
      chown jordan:jordan "$KIT/runs/STOP"
    fi
    prog "axi-gpu-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "292: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt" >&2
    exit 90
  fi
  if grep -qiE "$GPUBAD" "$OUT/kernel.txt" 2>/dev/null; then
    prog "axi-gpu-$1" FAILED "rc=$2, GPU fault/timeout (no NPU STOP): $(grep -iE "$GPUBAD" "$OUT/kernel.txt" | head -1)"
    echo "292: GPU fault / timeout during stage $1; evidence $OUT/kernel.txt" >&2
    exit 91
  fi
}

stage() {   # stage NAME CMD...
  local name=$1; shift
  prog "axi-gpu-$name" STARTING "AXI SRAM allocator/GPU stage $name: $*; out $OUT"
  sync
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sleep 1
  check_klog "$name" $rc
  cat "$OUT/$name.txt"
  if [ $rc -ne 0 ]; then
    prog "axi-gpu-$name" FAILED "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -1)"
    echo "292: stage $name rc=$rc, stopped" >&2; exit $rc
  fi
  prog "axi-gpu-$name" DONE "$(grep RESULT "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
}

if [ "$MODE" = run ]; then
  prog axi-gpu-load STARTING "insmod $MOD npu_kib=$NPU_KIB allow_cached=0; out $OUT"
  sync
  insmod "$MOD" npu_kib=$NPU_KIB allow_cached=0 research=0 || { prog axi-gpu-load FAILED "insmod rc=$?"; exit 1; }
  for i in $(seq 50); do [ -c /dev/alta-sram ] && break; sleep 0.1; done
  [ -c /dev/alta-sram ] || { prog axi-gpu-load FAILED "/dev/alta-sram did not appear"; exit 1; }
  chown jordan:jordan /dev/alta-sram
  sleep 1
  check_klog load 0
  prog axi-gpu-load DONE "$(ls -l /dev/alta-sram | awk '{print $1, $3, $NF}') $(grep alta-axi-sram /proc/iomem | head -1 | tr -s ' ') pool_used_kib=$(cat $MP/pool_used_kib)"

  stage alloc "${AS_J[@]}" "$TEST" $NPU_KIB
  echo 1 > $MP/allow_cached
  stage alloc-cached "${AS_J[@]}" "$TEST" $NPU_KIB cached
  echo 0 > $MP/allow_cached
  stage gpu "${AS_J[@]}" env "${VKENV[@]}" "$BENCH" --kib $NPU_KIB --hog 2,3,4
else
  stage gpu-ddr-only env "${VKENV[@]}" "$BENCH" --ddr-only --kib $NPU_KIB
fi
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
echo "292: all stages passed: $OUT"
