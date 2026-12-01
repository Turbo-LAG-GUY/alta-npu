#!/usr/bin/env bash
# 302 - SoC DMA: does the A311D's crypto block work as a general memory-copy engine, and how fast is it?
# Loads the bench-only research module alta_dma once per stage, reads its verdict, unloads it. Installs nothing.
# Why: research/soc-dma (2026-12-01, Jordan: "this SOC should have a dma system"). Every copy on this board is done by
#   a CPU; a background copy engine is what made the PS3's local stores pay off (NPU outputs copied aside for the
#   deferred two-chunk LLM overlap; staging data through the AXI SRAM without CPU time). The crypto block has a
#   plain-copy descriptor mode (vendor MODE_DMA 0x0). No driver uses it on this boot.
#   Facts the module relies on (research/soc-dma/HANDOFF.md, 2026-12-01 section):
#   - registers at 0xff63e000, not the DT's 0x3e000 (upstream v12 dts + Amlogic's vendor G12A tree);
#   - G12 = vendor "TXLX" layout: kick T0 = word 0 (table phys | 2), status STS0 = word 8, clear = write 0xf;
#   - the DMA clock gate (HHI_GCLK_OTHER2 bit 0) is read-only to Linux, so the module only reads it.
#
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE per stage; kernel log checked after each; any
# abort / SError / Oops / engine timeout / broken guard sets runs/STOP; NPU lock held so no NPU job runs meanwhile):
#   1. peek:   insmod stage=peek: read the clock gate; if on, read the engine's 18 registers twice. No writes.
#   2. smoke:  6 copies inside the module's own 64 KiB blocks, smallest first (64 B into the middle of a block), each
#              verified byte for byte, with every other byte of the destination buffer checked against its poison.
#   3. memset: 2 descriptors in mode 2 (MEMSET) into a guarded block, to learn what it fills with.
#   4. bench:  64 B .. 8 MiB copies (64 KiB descriptors; and 4 KiB descriptors for 64 KiB / 1 MiB / 8 MiB):
#              engine time kick -> done (polled), cache maintenance for the touched range, memcpy on the same CPU
#              (CPU 5, an A73); every rep a fresh pattern, fully verified, guards included.
#   5. irq:    the same with the engine's interrupt (GIC SPI 180) instead of polling: does it reach Linux, and the
#              kick -> interrupt -> wake latency. "No interrupt" is a finding, not a failure.
#   After each stage: rmmod alta_dma.
# Risk: the module drives a DMA engine with no IOMMU in front of it: a wrong descriptor could write anywhere in
#   physical memory. Guards: every descriptor is checked before every kick (only this module's own blocks, owner bit,
#   mode 0/2 only, length limit, end marker), identity mappings below 4 GiB only, 4 KiB tables, the first copy is 64 B
#   in the middle of a 64 KiB block, timeouts on every job (a stuck engine keeps its pages: they are leaked, never
#   freed). Reading the registers is itself new: if the firmware made the block secure-only, the first read could be
#   an external abort -> panic / hung board -> power-cycle. Save your work first.
#   After a crash: PROGRESS.md shows which "soc-dma-<stage>" was STARTING with no DONE. Incident; don't re-run it.
# Output: ~/alta-npu/runs/<stamp>-SOC-DMA/ (one .txt per stage = the module's kernel log lines, kernel.txt = whole
#   kernel log of the run, summary.txt = the BENCH / IRQ lines, meta.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/302-soc-dma-bench.sh                 (everything)
#         sudo bash ~/alta-npu/root-steps/302-soc-dma-bench.sh --until peek    (stop after: peek|smoke|memset|bench)
#         bash ~/alta-npu/root-steps/302-soc-dma-bench.sh --check              (no root: pre-flight only)
#         bash ~/alta-npu/root-steps/302-soc-dma-bench.sh --dry-run            (no root: the script's flow with a fake
#             insmod, no module; output + progress lines under ${TMPDIR:-/tmp})
# Revert: nothing to revert. The module is unloaded after every stage (lsmod | grep alta_dma -> nothing). If a
#   stage reports the engine STUCK, its buffers stay allocated (a few MiB) until the next reboot: reboot.
# Verify: lsmod | grep alta_dma (nothing); the run's summary.txt.
set -uo pipefail
# RETIRED 2026-12-01: module v1's peek reads all 18 words; word 1 (T1) is blocked by the firmware (synchronous external
# abort, run 20261201-124521; an earlier run hung the board). Use 303-soc-dma-bench-v2.sh (T0 + STS0 only).
echo "302: RETIRED - module v1 reads registers the firmware blocks (board hang / external abort). Use 303-soc-dma-bench-v2.sh." >&2
exit 1
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/soc-dma
MOD=$DIR/module/alta_dma-v1-307a1430.ko   # source: alta_dma-v1.c
PIN_MOD=307a14309139919872ab1aed7c0d1841c98cc0b8dc7082f0ebe7a34ec5ae9f7a
LOCK=/run/user/1000/alta-npu.lock
DTN=/sys/firmware/devicetree/base/soc/crypto@3e000
PDEV=/sys/bus/platform/devices/3e000.crypto
MODE=run UNTIL=irq
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --dry-run) MODE=dry ;;
    --until) UNTIL="${2:-}"; shift ;;
    *) echo "302: unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$UNTIL" in peek|smoke|memset|bench|irq) ;; *) echo "302: --until peek|smoke|memset|bench|irq" >&2; exit 2 ;; esac
die()  { echo "302: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
VM="$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)"
[ "$VM" = "$(uname -r)" ] || die "module built for $VM, running $(uname -r)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(tr -d '\0' < $DTN/compatible 2>/dev/null)" = "amlogic,g12a-crypto" ] || die "no amlogic,g12a-crypto node at $DTN"
[ -d "$PDEV" ] || die "platform device $PDEV missing"
[ -e "$PDEV/driver" ] && die "$PDEV already has a driver: $(basename "$(readlink -f "$PDEV/driver")")"
[ -d /sys/module/alta_dma ] && die "alta_dma is already loaded (left over?): check it, then sudo rmmod alta_dma"
[ -d /sys/module/amlogic_gxl_crypto ] && die "amlogic_gxl_crypto is loaded"
[ "$(cat /sys/devices/system/cpu/cpu5/online 2>/dev/null || echo 1)" = 1 ] || die "CPU 5 is offline"
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
MA=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$MA" -ge 400 ] || die "MemAvailable ${MA} MiB < 400 (the bench needs ~17 MiB in 64 KiB blocks; check memwatch first)"
echo "302: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), module pin OK, $PDEV unbound, MemAvailable ${MA} MiB)"
[ "$MODE" = check ] && { echo "302: --check done, nothing touched"; exit 0; }

if [ "$MODE" = dry ]; then
  BASE="${TMPDIR:-/tmp}"
  export ALTA_PROGRESS="$BASE/alta-302-dry-PROGRESS.md"
  echo "302: DRY RUN: fake insmod, no module, progress -> $ALTA_PROGRESS"
else
  [ "$(id -u)" -eq 0 ] || die "run with sudo (or --check / --dry-run)"
  BASE=$KIT/runs
  [ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
  exec 9< "$LOCK"
  flock -n 9 || die "an NPU job holds $LOCK"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$BASE/$STAMP-SOC-DMA
mkdir -p "$OUT"
cleanup() {
  if [ "$MODE" = run ] && [ -d /sys/module/alta_dma ]; then
    rmmod alta_dma && echo "302: alta_dma unloaded" || echo "302: WARNING: rmmod alta_dma failed (lsmod | grep alta_dma)" >&2
  fi
  [ "$MODE" = run ] && chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime) mode=$MODE"
  echo "module: $MOD sha256 $PIN_MOD"; uname -r
  grep -E 'MemAvailable|CmaFree|SwapFree' /proc/meminfo | tr -s ' '
  echo "cpu5 governor: $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor 2>/dev/null) cur $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq 2>/dev/null) kHz"
  echo "loadavg: $(cat /proc/loadavg)"; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|WARNING:|Call trace|bad page|alta_dma: .*(TIMEOUT|STUCK|GUARD BROKEN)'

set_stop() {   # set_stop STAGE WHY
  if [ "$MODE" = run ]; then
    printf '%s %s (SoC DMA bench, stage %s: %s)\n' "$(date -Is)" "$OUT" "$1" "$2" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
  fi
}

check_klog() {   # check_klog STAGE RC
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    set_stop "$1" "kernel messages"
    prog "soc-dma-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | cut -c1-300)"
    echo "302: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt. Reboot before anything else." >&2
    exit 90
  fi
}

fake_insmod() {   # dry run: what a passing stage prints
  local s=$1
  echo "alta_dma: v1 stage=$s cpu=5 device 3e000.crypto (DRY RUN)"
  echo "alta_dma: HHI_GCLK_OTHER2 = 00000001 (bit0 dma 1, ...) (DRY RUN)"
  [ "$s" = bench ] && echo "alta_dma: BENCH chunk=65536 size=4096 descs=1 jobs=1 reps=50 engine_med_ns=0 (DRY RUN)"
  [ "$s" = irq ] && echo "alta_dma: IRQ size=4096 reps=50 kick_to_irq_med_ns=0 (DRY RUN)"
  echo "alta_dma: RESULT stage=$s PASS rc=0"
}

stage() {   # stage NAME
  local s=$1 rc
  prog "soc-dma-$s" STARTING "SoC DMA stage $s: insmod $(basename "$MOD") stage=$s; out $OUT"
  sync
  if [ "$MODE" = run ]; then
    local c0
    c0="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
    insmod "$MOD" stage="$s"
    rc=$?
    sleep 1
    klog --after-cursor "$c0" -o short-monotonic | grep 'alta_dma:' > "$OUT/$s.txt"
  else
    fake_insmod "$s" > "$OUT/$s.txt"
    rc=0
  fi
  check_klog "$s" $rc
  cat "$OUT/$s.txt"
  if grep -qE 'alta_dma: .*(TIMEOUT|STUCK|GUARD BROKEN)' "$OUT/$s.txt" ||
     grep -E 'alta_dma: .*DATA MISMATCH' "$OUT/$s.txt" | grep -qv unaligned; then
    set_stop "$s" "engine misbehaved"
    prog "soc-dma-$s" FAILED "rc=$rc, engine misbehaved -> runs/STOP set: $(grep -E 'TIMEOUT|STUCK|GUARD BROKEN|DATA MISMATCH' "$OUT/$s.txt" | head -1 | cut -c1-300)"
    echo "302: stage $s: engine misbehaved -> STOP set. Reboot before anything else (its pages may still be in use)." >&2
    exit 91
  fi
  if [ $rc -ne 0 ]; then
    if [ "$s" = irq ] && grep -q 'interrupt does not reach Linux' "$OUT/$s.txt"; then
      prog "soc-dma-irq" NOTE "the engine's interrupt does not reach Linux: poll-only (finding, not a failure)"
      return 0
    fi
    prog "soc-dma-$s" FAILED "rc=$rc: $(grep -E 'REFUSED|RESULT|failed' "$OUT/$s.txt" | head -2 | tr '\n' ' ' | cut -c1-300)"
    echo "302: stage $s rc=$rc, stopped (no STOP set: nothing ran wild). See $OUT/$s.txt" >&2
    exit $rc
  fi
  [ "$MODE" = run ] && { rmmod alta_dma || { prog "soc-dma-$s" FAILED "rmmod failed"; exit 1; }; }
  local pat='BENCH|IRQ |memset pass|smoke.*ok'
  [ "$s" = peek ] && pat='HHI_GCLK|peek regs'
  prog "soc-dma-$s" DONE "$(grep -E "$pat" "$OUT/$s.txt" | sed 's/.*alta_dma: //' | head -3 | tr '\n' ' ' | cut -c1-400)"
}

prog 302 STARTING "SoC DMA bench (alta_dma $(basename "$MOD")), until $UNTIL; out $OUT"
for s in peek smoke memset bench irq; do
  stage "$s"
  [ "$UNTIL" = "$s" ] && break
done
{ grep -hE 'alta_dma: (HHI_GCLK|registers at|peek regs)' "$OUT/peek.txt"
  for s in smoke memset bench irq; do
    [ -f "$OUT/$s.txt" ] && grep -hE 'alta_dma: (smoke.*(ok|not exact)|memset pass|BENCH|IRQ |irq stage|bench: )' "$OUT/$s.txt"
  done; } 2>/dev/null | sed 's/.*alta_dma: //' > "$OUT/summary.txt"
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
prog 302 DONE "all stages until $UNTIL passed: $OUT (summary.txt)"
echo "302: done: $OUT/summary.txt"
cat "$OUT/summary.txt"
