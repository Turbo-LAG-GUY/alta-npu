#!/usr/bin/env bash
# 306 - SoC DMA + AXI SRAM, READ-ONLY diagnostic: what does the crypto DMA engine deliver when it reads SRAM addresses?
# Loads alta_dma v6 once with stage=sramdiag, reads its verdict, unloads it. Installs nothing.
# Why: 305 (runs/20261201-140633-SOC-DMA-SRAM) had the engine read 64 B at 0xff0c2000; the job finished but the
#   bytes in DRAM were not the SRAM's. v5 didn't log what it got, so the cause is open (Jordan: "what makes you so
#   sure it can't reach the AXI SRAM?"): not routed (fixed answer), the SRAM at another address in its view (window
#   data from elsewhere), or real DRAM hidden behind the register window (stable data that ignores the SRAM).
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE; NPU lock held, so no NPU job starts):
#   1. hold the SRAM's whole CPU/GPU part (512 KiB at 0xff080000) if it is free, else 256 KiB (0xff0c0000); both
#      contain 0xff0c2000;
#   2. insmod stage=sramdiag cpu=5: DRAM -> DRAM control copies (64 B, 4 KiB, 3x each); the CPU fills the window
#      with a pattern whose every 8-byte word names its own address and reads it back; the engine READS 64 B at
#      0xff0c2000, window start, window +1/4, window end, and 4 KiB mid-window, each into the middle of the
#      module's own DRAM block; all again with a second pattern. Each read logs the bytes, STS0, the descriptor
#      after write-back and the time, plus a classification; then a SUMMARY, TIMES and a VERDICT line.
#   3. rmmod, then release the SRAM. If the engine got STUCK, the SRAM stays held until reboot.
# Risk: low, the same kind of access 305 survived. The engine never writes to the SRAM: every descriptor's
#   destination is the module's DRAM block (checked before every kick; guards checked after every read), and the
#   CPU checks the window is unchanged after each read. Expected outcome for the data: NOT the SRAM's bytes - that
#   is what this step classifies, so a mismatch is not a failure. STOP is set only for kernel errors, a timeout,
#   a broken guard or a changed SRAM.
# Output: ~/alta-npu/runs/<stamp>-SOC-DMA-SRAMDIAG/ (diag.txt = the module's lines, kernel.txt, hold.txt,
#   clients.txt, summary.txt = the SUMMARY / TIMES / VERDICT lines, meta.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/306-soc-dma-sramdiag.sh
#         bash ~/alta-npu/root-steps/306-soc-dma-sramdiag.sh --check      (no root: pre-flight only)
# Revert: nothing to revert (lsmod | grep alta_dma -> nothing; /sys/class/misc/alta-sram/clients -> no pool entry).
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/soc-dma
MOD=$DIR/module/alta_dma-v6-fc273591.ko   # source: alta_dma-v6.c
PIN_MOD=fc2735912437e6b28faf837b885b8c0e1fdf07f1746978d3df60dec59ce97190
HOLD=$DIR/tools/sram_hold.py
PIN_HOLD=0ceb159925c04d595af66be59931da92c6b5fdc52ad4400557a124c1d8a7163e
LOCK=/run/user/1000/alta-npu.lock
DTN=/sys/firmware/devicetree/base/soc/crypto@3e000
PDEV=/sys/bus/platform/devices/3e000.crypto
CLIENTS=/sys/class/misc/alta-sram/clients
SP=/sys/module/alta_sram/parameters
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  "") ;;
  *) echo "306: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "306: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
[ -f "$HOLD" ] && [ "$(sha "$HOLD")" = "$PIN_HOLD" ] || die "helper missing or sha256 differs from the pin: $HOLD"
VM="$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)"
[ "$VM" = "$(uname -r)" ] || die "module built for $VM, running $(uname -r)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
TAINT=$(cat /proc/sys/kernel/tainted)
[ $((TAINT & (128 | 16))) -eq 0 ] || die "kernel tainted $TAINT: an oops (D) or machine check (M) happened this boot - reboot first"
[ "$(tr -d '\0' < $DTN/compatible 2>/dev/null)" = "amlogic,g12a-crypto" ] || die "no amlogic,g12a-crypto node at $DTN"
[ -d "$PDEV" ] || die "platform device $PDEV missing"
[ -e "$PDEV/driver" ] && die "$PDEV already has a driver: $(basename "$(readlink -f "$PDEV/driver")")"
[ -d /sys/module/alta_dma ] && die "alta_dma is already loaded (left over?): reboot"
[ "$(cat /sys/devices/system/cpu/cpu5/online 2>/dev/null || echo 1)" = 1 ] || die "CPU 5 is offline"
[ -c /dev/alta-sram ] && [ -r "$CLIENTS" ] || die "alta_sram (v4) is not loaded: no /dev/alta-sram"
[ "$(cat $SP/npu_kib)" = 512 ] || die "alta_sram npu_kib is $(cat $SP/npu_kib), not 512 (the module allows 0xff080000 up)"
[ "$(cat $SP/research)" = N ] || die "alta_sram research=Y: its whole-SRAM nodes ignore the split"
[ "$(cat $SP/npu_claims)" = 0 ] || die "an NPU program holds an SRAM claim"
FREE=$(sed -n 's/.*pool_free_kib=\([0-9]*\).*/\1/p' "$CLIENTS" | head -1)
[ "${FREE:-0}" -ge 256 ] || die "only ${FREE:-0} KiB free in the SRAM's CPU/GPU part (need 256): $(grep -v '^#' "$CLIENTS" | head -3)"
if [ "${FREE:-0}" -ge 512 ]; then KIB=512; else KIB=256; fi
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
MA=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$MA" -ge 200 ] || die "MemAvailable ${MA} MiB < 200"
echo "306: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), pins OK, SRAM CPU/GPU part ${FREE} KiB free -> will hold ${KIB} KiB, taint $TAINT)"
[ "$MODE" = check ] && { echo "306: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"
[ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
exec 9< "$LOCK"
flock -n 9 || die "an NPU job holds $LOCK"

OUT=$KIT/runs/$(date +%Y%m%d-%H%M%S)-SOC-DMA-SRAMDIAG
mkdir -p "$OUT"; chown jordan:jordan "$OUT"
HPID="" PID="" STUCK=0
cleanup() {
  if [ -d /sys/module/alta_dma ]; then
    rmmod alta_dma && echo "306: alta_dma unloaded" || { echo "306: WARNING: rmmod alta_dma failed" >&2; STUCK=1; }
  fi
  if [ -n "$HPID" ]; then
    if [ "$STUCK" = 1 ]; then
      echo "306: engine STUCK or module still loaded: the SRAM window stays held (helper pid ${PID:-$HPID}) until reboot" >&2
    else
      [ -n "${PID:-}" ] && kill "$PID" 2>/dev/null   # the python helper itself (runuser may sit in between)
      kill "$HPID" 2>/dev/null; wait "$HPID" 2>/dev/null
      grep -q "^pool ${PID:-x} " "$CLIENTS" && echo "306: WARNING: the SRAM window is still held" >&2 || echo "306: SRAM window released"
    fi
  fi
  chown -R jordan:jordan "$OUT"
}
trap cleanup EXIT
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime)"
  echo "module: $MOD sha256 $PIN_MOD"; echo "helper: $HOLD sha256 $PIN_HOLD"; uname -r; echo "taint: $TAINT"
  grep -E 'MemAvailable|CmaFree' /proc/meminfo | tr -s ' '
  echo "cpu5 governor: $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_governor 2>/dev/null) cur $(cat /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq 2>/dev/null) kHz"
  echo "loadavg: $(cat /proc/loadavg)"; } > "$OUT/meta.txt"

# ---- 1. hold the SRAM window ----
runuser -u jordan -- python3 -I "$HOLD" "$KIB" "$OUT/hold.txt" &
HPID=$!
for i in $(seq 1 50); do [ -s "$OUT/hold.txt" ] && break; kill -0 "$HPID" 2>/dev/null || break; sleep 0.1; done
[ -s "$OUT/hold.txt" ] || die "the SRAM helper did not get an allocation (see /dev/alta-sram, $CLIENTS)"
read -r OFF SIZE PID < "$OUT/hold.txt"
cp "$CLIENTS" "$OUT/clients.txt"
[ "$SIZE" = $((KIB * 1024)) ] || die "helper got $SIZE bytes, not $((KIB * 1024))"
grep -qE "^pool $PID \S+ $((OFF / 1024)) $KIB wc$" "$OUT/clients.txt" || die "the allocation (offset $OFF) is not in the clients list as the helper's: $(cat "$OUT/clients.txt")"
PHYS=$(printf '0x%x' $((0xff000000 + OFF)))
[ $((PHYS)) -ge $((0xff080000)) ] && [ $((PHYS + SIZE)) -le $((0xff100000)) ] || die "window $PHYS is outside the CPU/GPU part"
[ $((PHYS)) -le $((0xff0c2000)) ] && [ $((PHYS + SIZE)) -ge $((0xff0c2040)) ] || die "window $PHYS + $SIZE does not contain 0xff0c2000 (v5's read)"
echo "306: holding SRAM $PHYS + $KIB KiB (helper pid $PID)"

# ---- 2. the stage ----
prog 306 STARTING "SoC DMA + AXI SRAM read-only diagnostic (alta_dma $(basename "$MOD") stage=sramdiag cpu=5, window $PHYS + $KIB KiB held by pid $PID); out $OUT"
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
sync
insmod "$MOD" stage=sramdiag cpu=5 sram_phys="$PHYS" sram_len="$SIZE"
RC=$?
sleep 1
klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
grep 'alta_dma:' "$OUT/kernel.txt" > "$OUT/diag.txt"
sed 's/.*alta_dma: //' "$OUT/diag.txt"
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|WARNING:|Call trace|bad page|alta_dma: .*(TIMEOUT|STUCK|GUARD BROKEN|SRAM CHANGED|DATA MISMATCH)'
if grep -qiE "$BAD" "$OUT/kernel.txt"; then
  grep -qE 'STUCK|TIMEOUT' "$OUT/diag.txt" && STUCK=1
  printf '%s %s (SoC DMA + SRAM diagnostic, stage sramdiag: %s; not an NPU hang)\n' "$(date -Is)" "$OUT" \
    "$(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | sed 's/.*alta_dma: //' | cut -c1-80)" > "$KIT/runs/STOP"
  chown jordan:jordan "$KIT/runs/STOP"
  prog 306 FAILED "rc=$RC -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | cut -c1-300)"
  echo "306: kernel messages or engine misbehaviour -> STOP set. Evidence: $OUT. Reboot before anything else." >&2
  exit 90
fi
if [ $RC -ne 0 ]; then
  prog 306 FAILED "rc=$RC: $(grep -E 'REFUSED|RESULT|failed' "$OUT/diag.txt" | head -2 | tr '\n' ' ' | cut -c1-300)"
  echo "306: insmod rc=$RC (no STOP: nothing ran wild). See $OUT/diag.txt" >&2
  exit $RC
fi
rmmod alta_dma || { STUCK=1; prog 306 FAILED "rmmod failed"; exit 1; }
grep -E 'alta_dma: DIAG (SUMMARY|TIMES|VERDICT)' "$OUT/diag.txt" | sed 's/.*alta_dma: //' > "$OUT/summary.txt"
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
prog 306 DONE "sramdiag ran: $(grep VERDICT "$OUT/summary.txt" | sed 's/DIAG VERDICT: //' | cut -c1-120); $OUT/summary.txt"
cat "$OUT/summary.txt"
echo "306: done: $OUT/summary.txt"
