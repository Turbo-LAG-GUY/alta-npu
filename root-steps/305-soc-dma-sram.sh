#!/usr/bin/env bash
# 305 - SoC DMA + AXI SRAM: is the crypto block's DMA engine faster when the on-chip SRAM is one end of the copy?
# Loads alta_dma v5 once with stage=sram, reads its verdict, unloads it. Installs nothing.
# Why: 303 (2026-12-01, runs/20261201-135053) found the engine works but copies DRAM -> DRAM at only ~147 MB/s,
#   while MEMSET (write only) runs at ~460 MB/s: copies look bound by read latency. The 1 MiB AXI SRAM answers
#   much faster than DRAM (CPU: ~59 vs 133-159 ns). Jordan: "try the SRAM test".
# How the SRAM is shared: alta_sram v4 (loaded at boot) hands out CPU/GPU allocations from the top down, above the
#   NPU's 512 KiB floor, and never lets an NPU reservation or another allocation overlap a live one. This step holds
#   a 256 KiB allocation through /dev/alta-sram for the whole run (tools/sram_hold.py, run as jordan), checks it in
#   the driver's clients list, and gives the module only that window (sram_phys / sram_len). The module refuses any
#   window outside 0xff080000..0xff100000 and any descriptor outside the window or its own DRAM blocks.
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE; NPU lock held, so no NPU job starts):
#   1. hold 256 KiB of the SRAM (expect offset 768 KiB = 0xff0c0000 while the pool is empty);
#   2. insmod stage=sram cpu=5. First transfers, each verified (target bytes + every other byte of the window or
#      DRAM buffer): engine READS the SRAM (64 B first, into the middle of a DRAM block), then 4 KiB, 256 KiB; engine
#      WRITES the SRAM (64 B first, mid-window), 192 KiB; SRAM -> SRAM; MEMSET into the SRAM. Before the first read
#      and the first write it logs a crit-level "NEXT ..." line and waits 1.5 s, so a hang leaves its cause on disk.
#      Then the bench: SRAM->DRAM, DRAM->SRAM, DRAM->DRAM, SRAM->SRAM, MEMSET to SRAM / DRAM at 4 KiB / 64 KiB /
#      192 KiB, 20 reps each, every rep verified; and the CPU doing the same (memcpy_fromio / memcpy_toio).
#   3. rmmod, then release the SRAM. If the engine got STUCK, the SRAM stays held (helper left running) until reboot.
# Risk: the engine has never touched the SRAM. It may not reach it (a bus error: wrong data, a timeout, or a hung
#   board -> power-cycle). Writes go only to the held window and the module's own DRAM blocks (no IOMMU: the
#   per-descriptor check is the guard). Save your work first.
# Output: ~/alta-npu/runs/<stamp>-SOC-DMA-SRAM/ (sram.txt = the module's lines, kernel.txt, hold.txt, clients.txt,
#   summary.txt = the SRAM / SRAMCPU lines, meta.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/305-soc-dma-sram.sh
#         bash ~/alta-npu/root-steps/305-soc-dma-sram.sh --check      (no root: pre-flight only)
# Revert: nothing to revert (lsmod | grep alta_dma -> nothing; /sys/class/misc/alta-sram/clients -> no pool entry).
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
DIR=$KIT/research/soc-dma
MOD=$DIR/module/alta_dma-v5-4b25c28a.ko   # source: alta_dma-v5.c
PIN_MOD=4b25c28a50850d7708e9c51b90cae994c969f2696e6f2cdd641f8a346f88cc57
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
  *) echo "305: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "305: REFUSED: $*" >&2; exit 1; }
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
pgrep -f 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' > /dev/null && die "an NPU program is running: $(pgrep -af 'jb_prefill|jb_run|npu-run|npu-attempt|libteflon' | head -3)"
klog -b 0 | grep -qiE 'SError|external abort' && die "this boot already logged an SError / external abort - reboot first"
MA=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$MA" -ge 200 ] || die "MemAvailable ${MA} MiB < 200"
echo "305: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), pins OK, SRAM CPU/GPU part ${FREE} KiB free, taint $TAINT)"
[ "$MODE" = check ] && { echo "305: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"
[ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
exec 9< "$LOCK"
flock -n 9 || die "an NPU job holds $LOCK"

OUT=$KIT/runs/$(date +%Y%m%d-%H%M%S)-SOC-DMA-SRAM
mkdir -p "$OUT"; chown jordan:jordan "$OUT"
HPID="" PID="" STUCK=0
cleanup() {
  if [ -d /sys/module/alta_dma ]; then
    rmmod alta_dma && echo "305: alta_dma unloaded" || { echo "305: WARNING: rmmod alta_dma failed" >&2; STUCK=1; }
  fi
  if [ -n "$HPID" ]; then
    if [ "$STUCK" = 1 ]; then
      echo "305: engine STUCK or module still loaded: the SRAM window stays held (helper pid ${PID:-$HPID}) until reboot" >&2
    else
      [ -n "${PID:-}" ] && kill "$PID" 2>/dev/null   # the python helper itself (runuser may sit in between)
      kill "$HPID" 2>/dev/null; wait "$HPID" 2>/dev/null
      grep -q "^pool ${PID:-x} " "$CLIENTS" && echo "305: WARNING: the SRAM window is still held" >&2 || echo "305: SRAM window released"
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

# ---- 1. hold 256 KiB of the SRAM ----
runuser -u jordan -- python3 -I "$HOLD" 256 "$OUT/hold.txt" &
HPID=$!
for i in $(seq 1 50); do [ -s "$OUT/hold.txt" ] && break; kill -0 "$HPID" 2>/dev/null || break; sleep 0.1; done
[ -s "$OUT/hold.txt" ] || die "the SRAM helper did not get an allocation (see /dev/alta-sram, $CLIENTS)"
read -r OFF SIZE PID < "$OUT/hold.txt"
cp "$CLIENTS" "$OUT/clients.txt"
[ "$SIZE" = 262144 ] || die "helper got $SIZE bytes, not 262144"
grep -qE "^pool $PID \S+ $((OFF / 1024)) 256 wc$" "$OUT/clients.txt" || die "the allocation (offset $OFF) is not in the clients list as the helper's: $(cat "$OUT/clients.txt")"
PHYS=$(printf '0x%x' $((0xff000000 + OFF)))
[ $((PHYS)) -ge $((0xff080000)) ] && [ $((PHYS + SIZE)) -le $((0xff100000)) ] || die "window $PHYS is outside the CPU/GPU part"
echo "305: holding SRAM $PHYS + 256 KiB (helper pid $PID)"

# ---- 2. the stage ----
prog 305 STARTING "SoC DMA + AXI SRAM (alta_dma $(basename "$MOD") stage=sram cpu=5, window $PHYS + 256 KiB held by pid $PID); out $OUT"
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
sync
insmod "$MOD" stage=sram cpu=5 sram_phys="$PHYS" sram_len=262144
RC=$?
sleep 1
klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
grep 'alta_dma:' "$OUT/kernel.txt" > "$OUT/sram.txt"
cat "$OUT/sram.txt" | sed 's/.*alta_dma: //'
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|WARNING:|Call trace|bad page|alta_dma: .*(TIMEOUT|STUCK|GUARD BROKEN|DATA MISMATCH)'
if grep -qiE "$BAD" "$OUT/kernel.txt"; then
  grep -qE 'STUCK|TIMEOUT' "$OUT/sram.txt" && STUCK=1
  printf '%s %s (SoC DMA + SRAM, stage sram: %s; not an NPU hang)\n' "$(date -Is)" "$OUT" \
    "$(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | sed 's/.*alta_dma: //' | cut -c1-80)" > "$KIT/runs/STOP"
  chown jordan:jordan "$KIT/runs/STOP"
  prog 305 FAILED "rc=$RC -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1 | cut -c1-300)"
  echo "305: kernel messages or engine misbehaviour -> STOP set. Evidence: $OUT. Reboot before anything else." >&2
  exit 90
fi
if [ $RC -ne 0 ]; then
  prog 305 FAILED "rc=$RC: $(grep -E 'REFUSED|RESULT|failed' "$OUT/sram.txt" | head -2 | tr '\n' ' ' | cut -c1-300)"
  echo "305: insmod rc=$RC (no STOP: nothing ran wild). See $OUT/sram.txt" >&2
  exit $RC
fi
rmmod alta_dma || { STUCK=1; prog 305 FAILED "rmmod failed"; exit 1; }
grep -E 'alta_dma: (sram: window|SRAM kind|SRAMCPU)' "$OUT/sram.txt" | sed 's/.*alta_dma: //' > "$OUT/summary.txt"
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
prog 305 DONE "stage sram passed: $(grep -c 'SRAM kind' "$OUT/summary.txt") verified transfer kinds/sizes; $OUT/summary.txt"
echo "305: done: $OUT/summary.txt"
