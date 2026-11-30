#!/usr/bin/env bash
# 294 - does the AXI SRAM speed up the upscaler's GPU network? Loads module alta_sram v3, runs gpu/net/vk_net_tiles with
# its tile scratch in the SRAM (variant C) next to the same tiles in DDR (B) and the full-frame version (A), idle and
# with 3 CPU DDR hogs, unloads the module. Installs nothing. No NPU job.
# Written 2026-11-30 for part 2 of Jordan's "Let's do 1 & 2".
# Why: the GL hook's network slows from 96.7 to 162.9 ms per 540p frame (n16) when 3 CPU threads load DDR, so memory
#   matters for it. vk_net_tiles --ddr-only (2026-11-30, GPU only): A 235 / 273 ms, B (87x87 tiles, 512 KiB DDR scratch,
#   252 dispatches) 375 / 432 ms, B bit-identical to A, A within 0.00006 of a CPU reference. C vs B isolates the SRAM.
# What it does: insmod module/alta_sram.ko (v3, pinned) npu_kib=512, /dev/alta-sram to jordan for this run; stage
#   net: vk_net_tiles --kib 512 --hog 2,3,4 --runs 5 as jordan under the NPU guard (checks first: C must be
#   bit-identical to A); rmmod. Kernel log: etnaviv/abort/SError/Oops -> runs/STOP; panfrost fault -> exit 91, no STOP.
# Risk: low (same GPU + SRAM path as 292/293, more dispatches).
# Run:    sudo bash ~/alta-npu/root-steps/294-axi-sram-gpu-net.sh      (--check: no root, pre-flight only)
# Revert: nothing to revert; the module is unloaded at the end.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/axi-sram-cpu
MOD=$DIR/module/alta_sram-v3-a26a07e9.ko   # v3
PIN_MOD=a26a07e9f9b49acbdd304e63d61a5f89e9099454e212f45e782f6f75a9645fee
TEST=$DIR/lib/altasram_test-v2   # v2 build (source altasram_test-v2.c)
PIN_TEST=428abf1a748367b1d0875350d8a50a63cef5d28d38d26932b142f3939e25e4c0
BENCH=$DIR/gpu/net/vk_net_tiles
PIN_BENCH=bef146ef42b9627d754ae5fad01917571054a4be41eb903585678225c9b78b94
PIN_SPV=b7b04a7dfd81f5afb3b712e767a4e984e4b57cb56bde452afee771b0dc32601a   # gpu/net/conv.spv
GUARD=$HOME_J/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so
VKICD=/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json
NPU_KIB=512
LOCK=/run/user/1000/alta-npu.lock
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in --check) MODE=check ;; --dry-run) MODE=dry ;; '') ;; *) echo "294: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "294: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
[ "$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)" = "$(uname -r)" ] || die "module not built for $(uname -r)"
[ -x "$TEST" ] && [ "$(sha "$TEST")" = "$PIN_TEST" ] || die "allocator test missing or sha256 differs: $TEST"
[ -x "$BENCH" ] && [ "$(sha "$BENCH")" = "$PIN_BENCH" ] || die "GPU bench missing or sha256 differs: $BENCH"
[ "$(sha256sum < $DIR/gpu/net/conv.spv | cut -d' ' -f1)" = "$PIN_SPV" ] || die "shader sha256 differs"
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
echo "294: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), NPU node $NODE idle, pins OK)"
[ "$MODE" = check ] && { echo "294: --check done, nothing touched"; exit 0; }

VKENV=(LD_PRELOAD="$GUARD" PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 VK_DRIVER_FILES="$VKICD" VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1)
if [ "$MODE" = dry ]; then
  BASE="${TMPDIR:-/tmp}"
  export ALTA_PROGRESS="$BASE/alta-292-dry-PROGRESS.md"
  AS_J=()
  echo "294: DRY RUN: no module, GPU bench --ddr-only, progress -> $ALTA_PROGRESS"
else
  [ "$(id -u)" -eq 0 ] || die "run with sudo (or --check / --dry-run)"
  BASE=$KIT/runs
  AS_J=(runuser -u jordan --)
  [ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
  exec 9< "$LOCK"
  flock -n 9 || die "an NPU job holds $LOCK"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$BASE/$STAMP-AXI-GPU-NET
mkdir -p "$OUT"
[ "$MODE" = run ] && chown jordan:jordan "$OUT"
cleanup() {
  if [ "$MODE" = run ] && [ -d /sys/module/alta_sram ]; then
    echo 0 > $MP/allow_cached 2>/dev/null
    for i in $(seq 50); do [ "$(cat $MP/pool_allocs 2>/dev/null)" = 0 ] && break; sleep 0.1; done
    [ "$(cat $MP/pool_allocs 2>/dev/null)" = 0 ] || echo "294: WARNING: pool_allocs=$(cat $MP/pool_allocs) before rmmod" >&2
    rmmod alta_sram && echo "294: alta_sram unloaded" || echo "294: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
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
      printf '%s %s (kernel messages during the AXI SRAM GPU network test, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
      chown jordan:jordan "$KIT/runs/STOP"
    fi
    prog "axi-net-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "294: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt" >&2
    exit 90
  fi
  if grep -qiE "$GPUBAD" "$OUT/kernel.txt" 2>/dev/null; then
    prog "axi-net-$1" FAILED "rc=$2, GPU fault/timeout (no NPU STOP): $(grep -iE "$GPUBAD" "$OUT/kernel.txt" | head -1)"
    echo "294: GPU fault / timeout during stage $1; evidence $OUT/kernel.txt" >&2
    exit 91
  fi
}

stage() {   # stage NAME CMD...
  local name=$1; shift
  prog "axi-net-$name" STARTING "AXI SRAM GPU network stage $name: $*; out $OUT"
  sync
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sleep 1
  check_klog "$name" $rc
  cat "$OUT/$name.txt"
  if [ $rc -ne 0 ]; then
    prog "axi-net-$name" FAILED "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -1)"
    echo "294: stage $name rc=$rc, stopped" >&2; exit $rc
  fi
  prog "axi-net-$name" DONE "$(grep RESULT "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
}

if [ "$MODE" = run ]; then
  prog axi-net-load STARTING "insmod $MOD npu_kib=$NPU_KIB allow_cached=0; out $OUT"
  sync
  insmod "$MOD" npu_kib=$NPU_KIB allow_cached=0 research=0 || { prog axi-net-load FAILED "insmod rc=$?"; exit 1; }
  for i in $(seq 50); do [ -c /dev/alta-sram ] && break; sleep 0.1; done
  [ -c /dev/alta-sram ] || { prog axi-net-load FAILED "/dev/alta-sram did not appear"; exit 1; }
  chown jordan:jordan /dev/alta-sram
  sleep 1
  check_klog load 0
  prog axi-net-load DONE "$(ls -l /dev/alta-sram | awk '{print $1, $3, $NF}') $(grep alta-axi-sram /proc/iomem | head -1 | tr -s ' ') pool_used_kib=$(cat $MP/pool_used_kib)"

  stage net "${AS_J[@]}" env "${VKENV[@]}" "$BENCH" --kib $NPU_KIB --hog 2,3,4 --runs 5
else
  stage net-ddr-only env "${VKENV[@]}" "$BENCH" --ddr-only --kib $NPU_KIB --runs 3
fi
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
echo "294: all stages passed: $OUT"
