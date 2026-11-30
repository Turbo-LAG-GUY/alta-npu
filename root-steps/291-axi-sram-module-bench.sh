#!/usr/bin/env bash
# 291 - AXI SRAM through proper CPU mappings: load the research module alta_sram, test + benchmark the SRAM as
# write-combine (Normal non-cacheable) and as write-back cached memory, unload the module. Installs nothing.
# Written 2026-11-30 after root step 290 passed (Jordan ran it 2026-11-29 23:55, runs/20261129-235514-AXI-CPU-PROBE):
# the CPU can read and write all 1 MiB, and even through /dev/mem's slowest mapping (Device-nGnRnE) a load costs
# 52-54 ns vs DDR 138-145 ns, and 64-93 ns vs 456-638 ns while 3 threads saturate DDR. /dev/mem can't map a non-RAM
# address any other way on arm64, so the bandwidth (A73 read 1.8 GB/s) and the cached case are still unknown.
#
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE per stage; kernel log checked after each; any
# new etnaviv / abort / SError / Oops line sets runs/STOP; NPU lock held throughout; refuses if an NPU job runs):
#   1. insmod research/axi-sram-cpu/module/alta_sram.ko (sha256 pinned), wb mapping refused (allow_cached=0)
#   2. nc:  write-combine mapping: rw test (all widths, all 1 MiB), bench A73/A53, idle and with 3 DDR hogs
#   3. dev: Device-nGnRE mapping, bench A73 idle (compare with 290's nGnRnE)
#   4. wb:  allow_cached=1; cached mapping: rw test, CROSS test (write cached -> DC CIVAC -> read uncached, and the
#           reverse; proves cache maintenance works, which any CPU/NPU sharing depends on), bench A73/A53 idle + hogs;
#           the probe cleans + invalidates the whole range after every cached use; then allow_cached=0
#   5. rmmod alta_sram (only this research module; also on any early exit)
# Risk: nc sends merged (burst) writes, wb sends cache line fills and write-backs: bus transaction types the 290 test
#   never sent. If the SRAM's port rejects them, that's an external abort: panic / hung board, watchdog reset. The wb
#   part comes last, so the nc results are on disk first. Save your work and close Steam first. After a crash,
#   PROGRESS.md shows which "axi-mod-..." stage was STARTING with no DONE: incident, don't re-run that stage.
# Output: ~/alta-npu/runs/<stamp>-AXI-MOD-BENCH/ (one .txt per stage, kernel.txt, meta.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/291-axi-sram-module-bench.sh              (everything)
#         sudo bash ~/alta-npu/root-steps/291-axi-sram-module-bench.sh --until nc   (stop after: nc | dev | wb)
#         bash ~/alta-npu/root-steps/291-axi-sram-module-bench.sh --check           (no root: pre-flight only)
#         bash ~/alta-npu/root-steps/291-axi-sram-module-bench.sh --dry-run         (no root: whole flow with the
#             probe's --offline buffers, no module; output + progress lines under ${TMPDIR:-/tmp})
# Revert: nothing to revert. The module is unloaded at the end (lsmod | grep alta_sram -> nothing); nothing is
#   installed; the SRAM contents are restored after each stage (they're dead outside an NPU submit anyway).
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/axi-sram-cpu
PROBE=$DIR/axi_sram_probe
PIN_PROBE=843470c0ecafde844a6a7e8765dbbdbaadd8de58a5a7cd5573169a882ea1b628
MOD=$DIR/module/alta_sram-v1-e3207485.ko   # v1 build (source alta_sram-v1.c)
PIN_MOD=e3207485347ebbc810f2fcc784aeff3d9ad59debee2d485ccbc92c9336c73055
LOCK=/run/user/1000/alta-npu.lock
P=/sys/module/etnaviv/parameters
MP=/sys/module/alta_sram/parameters
MODE=run UNTIL=wb
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --dry-run) MODE=dry ;;
    --until) UNTIL="${2:-}"; shift ;;
    *) echo "291: unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$UNTIL" in nc|dev|wb) ;; *) echo "291: --until nc|dev|wb" >&2; exit 2 ;; esac
die()  { echo "291: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }

# ---- pre-flight ----
[ -x "$PROBE" ] && [ "$(sha "$PROBE")" = "$PIN_PROBE" ] || die "probe missing or sha256 differs from the pin: $PROBE"
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
VM="$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)"
[ "$VM" = "$(uname -r)" ] || die "module built for $VM, running $(uname -r)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(cat $P/keep_powered 2>/dev/null)" = Y ] || die "etnaviv keep_powered is not Y"
[ -z "$(tr -d '[:space:]' < $P/hw_job_clients 2>/dev/null)" ] || die "NPU clients present: $(tr '\n' ';' < $P/hw_job_clients)"
NODE=""
for d in /sys/class/drm/renderD*; do
  [ "$(basename "$(readlink -f "$d/device/driver")")" = etnaviv ] && NODE=/dev/dri/$(basename "$d")
done
[ -n "$NODE" ] || die "no etnaviv render node found"
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
HOLD=""
for f in /proc/[0-9]*/fd/*; do
  [ "$(readlink "$f" 2>/dev/null)" = "$NODE" ] && HOLD="$HOLD $(echo "$f" | cut -d/ -f3)"
done
[ -z "$HOLD" ] || die "processes hold the NPU node $NODE:$(for p in $HOLD; do printf ' %s(%s)' "$p" "$(cat /proc/$p/comm 2>/dev/null)"; done)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
[ -d /sys/module/alta_sram ] && die "alta_sram is already loaded (left over?): check it, then sudo rmmod alta_sram"
echo "291: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), NPU node $NODE idle, module + probe pins OK)"
[ "$MODE" = check ] && { echo "291: --check done, nothing touched"; exit 0; }

OFF=()
if [ "$MODE" = dry ]; then
  OFF=(--offline)
  BASE="${TMPDIR:-/tmp}"
  export ALTA_PROGRESS="$BASE/alta-291-dry-PROGRESS.md"
  echo "291: DRY RUN: probe --offline, no module, progress -> $ALTA_PROGRESS"
else
  [ "$(id -u)" -eq 0 ] || die "run with sudo (or --check / --dry-run)"
  BASE=$KIT/runs
  [ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
  exec 9< "$LOCK"
  flock -n 9 || die "an NPU job holds $LOCK"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$BASE/$STAMP-AXI-MOD-BENCH
mkdir -p "$OUT"
cleanup() {
  if [ "$MODE" = run ] && [ -d /sys/module/alta_sram ]; then
    echo 0 > $MP/allow_cached 2>/dev/null
    rmmod alta_sram && echo "291: alta_sram unloaded" || echo "291: WARNING: rmmod alta_sram failed (lsmod | grep alta_sram)" >&2
  fi
  [ "$MODE" = run ] && chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime) mode=$MODE"
  echo "probe: $PROBE sha256 $PIN_PROBE"; echo "module: $MOD sha256 $PIN_MOD"; echo "node: $NODE"; uname -r; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|etnaviv|ff100000\.npu|ff000000|ff63c|mmu fault|alta_sram.*(fail|error)'

check_klog() {   # check_klog NAME RC
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    if [ "$MODE" = run ]; then
      printf '%s %s (kernel messages during the AXI SRAM module bench, stage %s)\n' "$(date -Is)" "$OUT" "$1" > "$KIT/runs/STOP"
      chown jordan:jordan "$KIT/runs/STOP"
    fi
    prog "axi-mod-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "291: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt" >&2
    exit 90
  fi
}

stage() {   # stage NAME PROBE-ARGS...
  local name=$1; shift
  prog "axi-mod-$name" STARTING "AXI SRAM module bench stage $name: $PROBE ${OFF[*]} $*; out $OUT"
  sync
  "$PROBE" "${OFF[@]}" "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sleep 1
  check_klog "$name" $rc
  cat "$OUT/$name.txt"
  if [ $rc -ne 0 ]; then
    prog "axi-mod-$name" FAILED "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -1)"
    echo "291: stage $name rc=$rc, stopped" >&2; exit $rc
  fi
  prog "axi-mod-$name" DONE "$(grep RESULT "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
}

bench4() {   # bench4 MAP: A73 + A53, idle + 3 DDR hogs
  stage "$1-bench-a73"     --map "$1" bench --cpu 5
  stage "$1-bench-a73-hog" --map "$1" bench --cpu 5 --hog 2,3,4
  stage "$1-bench-a53"     --map "$1" bench --cpu 1
  stage "$1-bench-a53-hog" --map "$1" bench --cpu 1 --hog 2,3,4
}

# 1. module
if [ "$MODE" = run ]; then
  prog axi-mod-load STARTING "insmod $MOD (allow_cached=0); out $OUT"
  sync
  insmod "$MOD" allow_cached=0 || { prog axi-mod-load FAILED "insmod rc=$?"; exit 1; }
  for i in $(seq 50); do [ -c /dev/alta-sram-nc ] && [ -c /dev/alta-sram-dev ] && [ -c /dev/alta-sram-wb ] && break; sleep 0.1; done
  [ -c /dev/alta-sram-nc ] || { prog axi-mod-load FAILED "device nodes did not appear"; exit 1; }
  sleep 1
  check_klog load 0
  prog axi-mod-load DONE "$(ls -l /dev/alta-sram-* | awk '{print $1, $NF}' | tr '\n' ' ') $(grep alta-axi-sram /proc/iomem | head -1 | tr -s ' ')"
fi

# 2. write-combine (Normal non-cacheable)
stage nc-rw --map nc rw
bench4 nc
[ "$UNTIL" = nc ] && exit 0

# 3. Device-nGnRE, one bench for comparison with 290's nGnRnE
stage dev-bench-a73 --map dev bench --cpu 5
[ "$UNTIL" = dev ] && exit 0

# 4. write-back cached
[ "$MODE" = run ] && echo 1 > $MP/allow_cached
stage wb-rw --map wb rw
stage wb-cross --map wb cross
bench4 wb
[ "$MODE" = run ] && echo 0 > $MP/allow_cached
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
echo "291: all stages passed: $OUT"
