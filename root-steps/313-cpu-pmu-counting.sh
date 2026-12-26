#!/usr/bin/env bash
# 313 - CPU performance counters (counting only) for perf, until the next reboot.
# Loads alta_cpu_pmu.ko once. It adds a device-tree node at run time, / { alta-cpu-pmu { compatible =
#   "arm,armv8-pmuv3"; } }, with no interrupts; the kernel's own PMUv3 driver binds it. Installs nothing.
# Why: the board's device tree has no arm-pmu node, so perf has no hardware events (no cycles, cache or TLB counts).
#   The AXI SRAM v3 ideas (page tables in the SRAM, a hot program-piece manager) need real programs' TLB-refill and
#   cache-refill counts to know what they could gain (research/axi-sram-pagetables/README.md). Jordan 2026-12-24:
#   "you can tackle this next too: CPU performance counters".
# What you get: PMU "armv8_pmuv3" on all 6 cores. perf stat works (as jordan: own processes, user space; system-wide
#   or kernel counts also need perf_event_paranoid <= 0, root step 301). Sampling (perf record -e cycles) is refused
#   without interrupts: use -e cpu-clock for that. 32-bit counters wrap after ~2 s of cycles: use perf stat -I 1000 on
#   long runs, or chained 64-bit counters (armv8_pmuv3/<event>,long/).
# Risk: low. No interrupt is claimed. The driver reads and writes the PMU registers; the kernel booted at EL2 and
#   already reads PMCR_EL0 at every boot (EL2 setup), so the firmware doesn't trap them. Worst expected case: the
#   probe fails and prints "failed to probe PMU!" (nothing else changes).
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE):
#   pre-flight; insmod; check that a PMU appeared in /sys/bus/event_source/devices; list its events; one short
#   perf stat as jordan (cycles + instructions of `ls`) to prove counting works.
# Output: ~/alta-npu/runs/<stamp>-CPU-PMU/ (kernel.txt, events.txt, perfstat.txt, summary.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/313-cpu-pmu-counting.sh
#         bash ~/alta-npu/root-steps/313-cpu-pmu-counting.sh --check      (no root: pre-flight only)
# Revert: reboot (the module can't be unloaded on purpose: the PMU driver has no remove; nothing loads it at boot).
set -uo pipefail
KIT=/home/jordan/alta-npu
MOD=$KIT/research/cpu-pmu/module/alta_cpu_pmu-99b10e6b.ko   # source: alta_cpu_pmu.c + alta_cpu_pmu.dtso, build.sh
PIN_MOD=99b10e6b524f4d37a04cf16bf58b462af4097863d9ae54698c8209419e24cb82
EVDIR=/sys/bus/event_source/devices
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  "") ;;
  *) echo "313: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "313: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
pmus() { ls -d $EVDIR/armv8* $EVDIR/*pmuv3* 2>/dev/null | sort -u; }

# ---- pre-flight ----
[ -f "$MOD" ] && [ "$(sha "$MOD")" = "$PIN_MOD" ] || die "module missing or sha256 differs from the pin: $MOD"
VM="$(modinfo -F vermagic "$MOD" | cut -d' ' -f1)"
[ "$VM" = "$(uname -r)" ] || die "module built for $VM, running $(uname -r)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
TAINT=$(cat /proc/sys/kernel/tainted)
[ $((TAINT & (128 | 16))) -eq 0 ] || die "kernel tainted $TAINT: an oops (D) or machine check (M) happened this boot - reboot first"
[ -d /sys/module/alta_cpu_pmu ] && die "alta_cpu_pmu is already loaded this boot (nothing to do; reboot to undo)"
[ -n "$(pmus)" ] && die "a CPU PMU already exists: $(pmus | tr '\n' ' ')"
[ -d /proc/device-tree/alta-cpu-pmu ] && die "/alta-cpu-pmu node already exists"
# /usr/bin/perf is Ubuntu's wrapper, which wants linux-tools for this exact kernel; any real perf binary counts fine
PERF=$(ls /usr/lib/linux-tools-*/perf /usr/lib/linux-tools/*/perf 2>/dev/null | head -1)
[ -x "$PERF" ] || die "no perf binary under /usr/lib/linux-tools*"
echo "313: pre-flight OK (module $(basename "$MOD"), kernel $(uname -r), taint $TAINT)"
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo"

# ---- run ----
OUT=$KIT/runs/$(date +%Y%m%d-%H%M%S)-CPU-PMU
mkdir -p "$OUT"; chown jordan:jordan "$OUT"
finish() { chown -R jordan:jordan "$OUT"; }
trap finish EXIT
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
prog 313 STARTING "counting-only CPU PMU: insmod $(basename "$MOD"); out $OUT"
sync
insmod "$MOD"; RC=$?
sleep 1
journalctl -k --no-pager -q --since "$SINCE" > "$OUT/kernel.txt" 2>&1
if [ $RC -ne 0 ]; then
  prog 313 FAILED "insmod rc=$RC: $(grep -iE 'alta_cpu_pmu|perfevents|pmu' "$OUT/kernel.txt" | tail -2 | tr '\n' ' ' | cut -c1-300)"
  exit 1
fi
P=$(pmus | head -1)
if [ -z "$P" ]; then
  prog 313 FAILED "module loaded but no PMU appeared: $(grep -iE 'perfevents|pmu' "$OUT/kernel.txt" | tail -2 | tr '\n' ' ' | cut -c1-300)"
  exit 1
fi
{ echo "pmu: $P (type $(cat "$P/type"), cpus $(cat "$P/cpus" 2>/dev/null))"; ls "$P/events" 2>/dev/null; } > "$OUT/events.txt"
sudo -u jordan "$PERF" stat -x, -e cycles:u,instructions:u -- ls / > /dev/null 2> "$OUT/perfstat.txt"; PRC=$?
{
  echo "PMU: $P"
  grep -iE 'alta_cpu_pmu|perfevents' "$OUT/kernel.txt"
  echo "events: $(ls "$P/events" 2>/dev/null | wc -l)"
  echo "perf stat (jordan, ls /): rc=$PRC"; cat "$OUT/perfstat.txt"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
if [ $PRC -ne 0 ] || ! grep -qE '^[0-9]+,,cycles' "$OUT/perfstat.txt"; then
  prog 313 FAILED "PMU $P registered but perf stat did not count cycles (rc=$PRC); $OUT/summary.txt"
  exit 1
fi
prog 313 DONE "CPU PMU $(basename "$P") registered (counting only, until reboot), $(ls "$P/events" | wc -l) named events, perf stat counts cycles; $OUT/summary.txt"
