#!/usr/bin/env bash
# 303 - SoC DMA, second try: does the A311D's crypto block work as a general memory-copy engine, and how fast is it?
# Same stages as 302, with module v2, which touches ONLY T0 (word 0) and STS0 (word 8). Installs nothing.
# Why: 302 (module v1) failed in its first stage. v1's peek read all 18 words of the block:
#   - run 20261201-124106 (boot cac6f2d6, up 37 h): the board hung, nothing reached the journal;
#   - run 20261201-124521 (boot 24cfaccc, fresh boot): word 0 (T0) read fine, word 1 (T1) gave a synchronous
#     external abort on CPU 1 (oops in dump_regs, insmod killed, runs/STOP set). The NPU was not involved.
#   So the firmware blocks Linux from at least T1. The vendor driver only ever uses T0 and STS0
#   (meson_txlx_data: .thread = TXLX_DMA_T0, .status = TXLX_DMA_STS0), upstream's G12 support uses one flow (T0), and
#   v2 does exactly that: rd()/wr() refuse every other offset. The HHI clock-gate read is gone (it read 0xdeadbeff:
#   hidden from Linux, meaningless). Before the first STS0 read and the first kick the module logs a crit-level
#   "alta_dma: NEXT ..." line (journald writes it to disk at once) and pauses 1.5 s, so a hang leaves its cause.
#   peek/smoke/memset run on CPU 1 (an A53: the core where the abort was survivable); bench/irq on CPU 5 (an A73,
#   for the memcpy comparison), once smoke has shown the writes are safe.
#   2026-12-01: v2 passed peek (runs/20261201-133550) and smoke (runs/20261201-133655: copies exact, ~146 MB/s on
#   CPU 1). Module pin moved to v3 = v2 with memset's first pass at 64 B mid-block (MEMSET's length unit untested).
#   v3 passed memset (runs/20261201-134221); its bench was refused by its own check at the 2nd kick (the engine
#   clears OWN on finished descriptors; tables were built once per size). Pin moved to v4 = v3 + re-arm each rep.
#
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE per stage; kernel log checked after each; any
# abort / SError / Oops / engine timeout / broken guard sets runs/STOP; NPU lock held so no NPU job runs meanwhile):
#   1. peek:   read T0 (known OK), then STS0 (never read yet), then both again. No writes.
#   2. smoke:  first writes: 6 copies inside the module's own 64 KiB blocks, smallest first (64 B into the middle of a
#              block), each verified byte for byte, every other byte of the destination checked against its poison.
#   3. memset: mode 2 (MEMSET) into a guarded block, 64 B first, then 4 KiB, to learn what it fills with.
#   4. bench:  64 B .. 8 MiB copies (64 KiB descriptors; and 4 KiB descriptors for 64 KiB / 1 MiB / 8 MiB):
#              engine time kick -> done (polled), cache maintenance for the touched range, memcpy on the same CPU
#              (CPU 5, an A73); every rep a fresh pattern, fully verified, guards included.
#   5. irq:    the same with the engine's interrupt (GIC SPI 180) instead of polling. "No interrupt" is a finding.
#   After each stage: rmmod alta_dma.
# Risk: (a) the first STS0 read (peek) could abort like T1 did (oops: reboot needed) or hang the board like the first
#   302 run did (power-cycle). (b) the first T0 write (smoke) could be refused; a refused write comes back late, as an
#   SError -> panic -> power-cycle. (c) the engine has no IOMMU: a wrong descriptor could write anywhere in physical
#   memory. Guards for (c) as in 302: every descriptor checked before every kick (own blocks only, owner bit, mode
#   0/2, length limit, end marker), identity mappings below 4 GiB, 4 KiB tables, first copy 64 B mid-block,
#   timeouts (a stuck engine's pages are leaked, never freed). Save your work first.
#   After a crash: `journalctl -b -1 -k | grep alta_dma` shows the last "NEXT ..." line = the access that did it;
#   PROGRESS.md shows which "soc-dma-<stage>" was STARTING with no DONE. Incident; don't re-run it.
# Output: ~/alta-npu/runs/<stamp>-SOC-DMA/ (one .txt per stage = the module's kernel log lines, kernel.txt = whole
#   kernel log of the run, summary.txt = the BENCH / IRQ lines, meta.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/303-soc-dma-bench-v2.sh                 (everything)
#         sudo bash ~/alta-npu/root-steps/303-soc-dma-bench-v2.sh --until peek    (stop after: peek|smoke|memset|bench)
#         bash ~/alta-npu/root-steps/303-soc-dma-bench-v2.sh --check              (no root: pre-flight only)
#         bash ~/alta-npu/root-steps/303-soc-dma-bench-v2.sh --dry-run            (no root: flow with a fake insmod)
# Revert: nothing to revert. The module is unloaded after every stage (lsmod | grep alta_dma -> nothing). If a
#   stage reports the engine STUCK, its buffers stay allocated (a few MiB) until the next reboot: reboot.
# Verify: lsmod | grep alta_dma (nothing); the run's summary.txt.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/soc-dma
MOD=$DIR/module/alta_dma-v4-e9aaa6af.ko   # source: alta_dma-v4.c (v3 + bench/irq re-arm descriptors each rep)
PIN_MOD=e9aaa6afe665e6d19c64eaedb210d54ab3f0599440c49612009d613bcf245d45
LOCK=/run/user/1000/alta-npu.lock
DTN=/sys/firmware/devicetree/base/soc/crypto@3e000
PDEV=/sys/bus/platform/devices/3e000.crypto
MODE=run UNTIL=irq
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --dry-run) MODE=dry ;;
    --until) UNTIL="${2:-}"; shift ;;
    *) echo "303: unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$UNTIL" in peek|smoke|memset|bench|irq) ;; *) echo "303: --until peek|smoke|memset|bench|irq" >&2; exit 2 ;; esac
die()  { echo "303: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
cpu_for() { case "$1" in peek|smoke|memset) echo 1 ;; *) echo 5 ;; esac; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
VM="$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)"
[ "$VM" = "$(uname -r)" ] || die "module built for $VM, running $(uname -r)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
TAINT=$(cat /proc/sys/kernel/tainted)
[ $((TAINT & (128 | 16))) -eq 0 ] || die "kernel tainted $TAINT: an oops (D) or machine check (M) happened this boot - reboot first"
[ "$(tr -d '\0' < $DTN/compatible 2>/dev/null)" = "amlogic,g12a-crypto" ] || die "no amlogic,g12a-crypto node at $DTN"
[ -d "$PDEV" ] || die "platform device $PDEV missing"
[ -e "$PDEV/driver" ] && die "$PDEV already has a driver: $(basename "$(readlink -f "$PDEV/driver")")"
[ -d /sys/module/alta_dma ] && die "alta_dma is already loaded (left over?): reboot"
[ -d /sys/module/amlogic_gxl_crypto ] && die "amlogic_gxl_crypto is loaded"
for c in 1 5; do
  [ "$(cat /sys/devices/system/cpu/cpu$c/online 2>/dev/null || echo 1)" = 1 ] || die "CPU $c is offline"
done
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
MA=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$MA" -ge 400 ] || die "MemAvailable ${MA} MiB < 400 (the bench needs ~17 MiB in 64 KiB blocks; check memwatch first)"
echo "303: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), module pin OK, $PDEV unbound, taint $TAINT, MemAvailable ${MA} MiB)"
[ "$MODE" = check ] && { echo "303: --check done, nothing touched"; exit 0; }

if [ "$MODE" = dry ]; then
  BASE="${TMPDIR:-/tmp}"
  export ALTA_PROGRESS="$BASE/alta-303-dry-PROGRESS.md"
  echo "303: DRY RUN: fake insmod, no module, progress -> $ALTA_PROGRESS"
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
    rmmod alta_dma && echo "303: alta_dma unloaded" || echo "303: WARNING: rmmod alta_dma failed (lsmod | grep alta_dma)" >&2
  fi
  [ "$MODE" = run ] && chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime) mode=$MODE"
  echo "module: $MOD sha256 $PIN_MOD"; uname -r; echo "taint: $TAINT"
  grep -E 'MemAvailable|CmaFree|SwapFree' /proc/meminfo | tr -s ' '
  echo "cpu5 governor: $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor 2>/dev/null) cur $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq 2>/dev/null) kHz"
  echo "loadavg: $(cat /proc/loadavg)"; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|WARNING:|Call trace|bad page|alta_dma: .*(TIMEOUT|STUCK|GUARD BROKEN)'

set_stop() {   # set_stop STAGE WHY
  if [ "$MODE" = run ]; then
    printf '%s %s (SoC DMA bench v2, stage %s: %s; not an NPU hang)\n' "$(date -Is)" "$OUT" "$1" "$2" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
  fi
}

check_klog() {   # check_klog STAGE RC
  [ -n "$CURSOR" ] && klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt" 2>/dev/null; then
    set_stop "$1" "kernel messages"
    prog "soc-dma-$1" FAILED "rc=$2, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | cut -c1-300)"
    echo "303: kernel messages during stage $1 -> STOP set; evidence $OUT/kernel.txt. Reboot before anything else." >&2
    exit 90
  fi
}

fake_insmod() {   # dry run: what a passing stage prints
  local s=$1
  echo "alta_dma: v4 stage=$s cpu=$(cpu_for "$s") device 3e000.crypto; registers used: T0 (word 0) and STS0 (word 8) only (DRY RUN)"
  [ "$s" = peek ] && echo "alta_dma: peek: T0 (word 0) = 00000000 on cpu 1 (DRY RUN)" && echo "alta_dma: peek: STS0 (word 8) = 00000000 (DRY RUN)"
  [ "$s" = bench ] && echo "alta_dma: BENCH chunk=65536 size=4096 descs=1 jobs=1 reps=50 engine_med_ns=0 (DRY RUN)"
  [ "$s" = irq ] && echo "alta_dma: IRQ size=4096 reps=50 kick_to_irq_med_ns=0 (DRY RUN)"
  echo "alta_dma: RESULT stage=$s PASS rc=0"
}

stage() {   # stage NAME
  local s=$1 rc c
  c=$(cpu_for "$s")
  prog "soc-dma-$s" STARTING "SoC DMA v4 stage $s on cpu $c: insmod $(basename "$MOD") stage=$s cpu=$c; out $OUT"
  sync
  if [ "$MODE" = run ]; then
    local c0
    c0="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
    insmod "$MOD" stage="$s" cpu="$c"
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
    echo "303: stage $s: engine misbehaved -> STOP set. Reboot before anything else (its pages may still be in use)." >&2
    exit 91
  fi
  if [ $rc -ne 0 ]; then
    if [ "$s" = irq ] && grep -q 'interrupt does not reach Linux' "$OUT/$s.txt"; then
      prog "soc-dma-irq" NOTE "the engine's interrupt does not reach Linux: poll-only (finding, not a failure)"
      return 0
    fi
    prog "soc-dma-$s" FAILED "rc=$rc: $(grep -E 'REFUSED|RESULT|failed' "$OUT/$s.txt" | head -2 | tr '\n' ' ' | cut -c1-300)"
    echo "303: stage $s rc=$rc, stopped (no STOP set: nothing ran wild). See $OUT/$s.txt" >&2
    exit $rc
  fi
  [ "$MODE" = run ] && { rmmod alta_dma || { prog "soc-dma-$s" FAILED "rmmod failed"; exit 1; }; }
  local pat='BENCH|IRQ |memset pass|smoke.*ok'
  [ "$s" = peek ] && pat='peek: '
  prog "soc-dma-$s" DONE "$(grep -E "$pat" "$OUT/$s.txt" | sed 's/.*alta_dma: //' | head -3 | tr '\n' ' ' | cut -c1-400)"
}

prog 303 STARTING "SoC DMA bench v4 (alta_dma $(basename "$MOD"), T0+STS0 only), until $UNTIL; out $OUT"
for s in peek smoke memset bench irq; do
  stage "$s"
  [ "$UNTIL" = "$s" ] && break
done
{ grep -hE 'alta_dma: (peek|registers at)' "$OUT/peek.txt"
  for s in smoke memset bench irq; do
    [ -f "$OUT/$s.txt" ] && grep -hE 'alta_dma: (smoke.*(ok|not exact)|memset pass|BENCH|IRQ |irq stage|bench: )' "$OUT/$s.txt"
  done; } 2>/dev/null | sed 's/.*alta_dma: //' > "$OUT/summary.txt"
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
prog 303 DONE "all stages until $UNTIL passed: $OUT (summary.txt)"
echo "303: done: $OUT/summary.txt"
cat "$OUT/summary.txt"
