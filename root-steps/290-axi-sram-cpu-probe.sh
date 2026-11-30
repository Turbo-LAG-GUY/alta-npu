#!/usr/bin/env bash
# 290 - first CPU access to the NPU's 1 MiB AXI SRAM (physical 0xff000000), stage by stage. Installs nothing.
# Written 2026-11-29 after Jordan asked to put the mostly idle AXI SRAM to use for the whole system or general compute.
# NOT RUN YET. Needs Jordan's OK and Jordan's sudo.
#
# Why: until now only the NPU touched the SRAM (etnaviv patch 0005 maps it into the NPU MMU only), so it sits idle
#   except during upscaler / demo jobs (the LLM engine leaves it off: measured slower there). The S922X datasheet
#   (rev 0.2, Table 6-1; same G12B die) lists FF000000-FF0FFFFF "AXI_SRAM" in the SYSTEM memory map beside mali, USB
#   and ETH, with its own memory power-down bits (HHI_MEM_PD_REG0 [21:20]) and the nic/cci clock (HHI 0x6b), not the
#   NPU's. So the CPU (and maybe the Mali) may be able to use it. Whether the CPU can reach it, and how fast, decides
#   every later use; nothing can be planned without that number.
# What it does: runs research/axi-sram-cpu/axi_sram_probe (sha256 pinned below) as root through /dev/mem
#   (this kernel has STRICT_DEVMEM off), one stage at a time, stopping at the first problem:
#     regs   reads 5 clock/power registers in the always-on HHI block (read only); stops if the SRAM's memory
#            power-down bits are not 0
#     read1  ONE aligned 32-bit read of the SRAM's last word  <- the risky moment
#     rw     top 4 KiB: write/read back at 64/32/16/8-bit width, then all 1 MiB (missing/aliased memory); every byte
#            is put back afterwards (the contents are dead outside an NPU submit anyway)
#     bench  latency and bandwidth, SRAM vs DDR, on an A73 (cpu5) and an A53 (cpu1), idle and with 3 DDR hog threads
#            on cpu2-4 (~1 s of full CPU each; the desktop stutters briefly)
#   Before each stage: a STARTING line in PROGRESS.md (fsynced), after it DONE / FAILED. Between stages the kernel
#   log is checked; any new etnaviv / abort / SError / Oops line stops the run and sets runs/STOP.
#   Holds the NPU lock (/run/user/1000/alta-npu.lock) the whole time, so no NPU job can start; refuses if one is
#   running, if any process has the NPU node open, or if runs/STOP is set.
# Risk: if the interconnect rejects a CPU access (address not routed, or secure-only), the read in stage read1 is an
#   external abort: kernel panic or a hung board. The hardware watchdog (step 090) should reset it; if not, power
#   cycle. Save your work and close Steam first. After such a crash PROGRESS.md shows "axi-cpu-read1 STARTING" with no
#   DONE: treat as an incident, do not re-run.
# Output: ~/alta-npu/runs/<stamp>-AXI-CPU-PROBE/ (one .txt per stage + kernel.txt), owned by jordan.
# Run:    sudo bash ~/alta-npu/root-steps/290-axi-sram-cpu-probe.sh               (all stages)
#         sudo bash ~/alta-npu/root-steps/290-axi-sram-cpu-probe.sh --until read1 (stop after a stage: regs|read1|rw)
#         bash ~/alta-npu/root-steps/290-axi-sram-cpu-probe.sh --check            (no root: pre-flight + offline test)
#         sudo bash ~/alta-npu/root-steps/290-axi-sram-cpu-probe.sh --accept-pd --until read1
#             (go on although HHI_MEM_PD_REG0[21:20] = 3. First real run, 2026-11-29 22:57, boot 52a00d16, read
#             0xfffc00f3: the datasheet's "Axi srame memory PD" bits say POWERED DOWN although NPU jobs use the SRAM
#             correctly, so those bits likely don't power the memory at 0xff000000. Only with Jordan's explicit go.)
# Revert: nothing to revert. No file outside runs/ and PROGRESS.md is written, nothing is installed or loaded.
set -uo pipefail
HOME_J=/home/jordan
KIT=$HOME_J/alta-npu
PROBE=$KIT/research/axi-sram-cpu/axi_sram_probe-v1   # v1 binary (source: axi_sram_probe.v1-fb3ab552.c)
PIN=fb3ab55280f6090d9ebf2e0404d66472d9dfd32cb81ec20a0ee2f1518a8d8b81
LOCK=/run/user/1000/alta-npu.lock
P=/sys/module/etnaviv/parameters
MODE=run UNTIL=bench ACCEPT_PD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --until) UNTIL="${2:-}"; shift ;;
    --accept-pd) ACCEPT_PD=1 ;;
    *) echo "290: unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$UNTIL" in regs|read1|rw|bench) ;; *) echo "290: --until regs|read1|rw|bench" >&2; exit 2 ;; esac
die()  { echo "290: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
klog() { journalctl -k --no-pager -q "$@" 2>/dev/null; }

# ---- pre-flight (both modes) ----
[ -x "$PROBE" ] || die "probe not built: $PROBE"
[ "$(sha256sum < "$PROBE" | cut -d' ' -f1)" = "$PIN" ] || die "probe sha256 differs from the pin (rebuilt or changed?)"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
[ "$(cat $P/keep_powered 2>/dev/null)" = Y ] || die "etnaviv keep_powered is not Y (the NPU block may be powered off)"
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
echo "290: pre-flight OK (boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), NPU node $NODE idle, keep_powered Y, no STOP)"

if [ "$MODE" = check ]; then
  [ "$(id -u)" -eq 0 ] && HOLD_NOTE="(as root: process scan complete)" || HOLD_NOTE="(not root: only your own processes were scanned)"
  echo "290: --check $HOLD_NOTE; offline self-test of the probe:"
  "$PROBE" --offline regs > /dev/null && "$PROBE" --offline rw | tail -1 && echo "290: --check done, nothing touched"
  exit 0
fi
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

# ---- lock: no NPU job may start while the CPU touches the SRAM ----
[ -e "$LOCK" ] || runuser -u jordan -- touch "$LOCK"
exec 9< "$LOCK"
flock -n 9 || die "an NPU job holds $LOCK"

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$KIT/runs/$STAMP-AXI-CPU-PROBE
mkdir -p "$OUT"
trap 'chown -R jordan:jordan "$OUT"' EXIT
CURSOR="$(klog -n 0 --show-cursor | sed -n 's/^-- cursor: //p')"
{ echo "start: $(date -Is) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) up=$(cut -d' ' -f1 /proc/uptime)"
  echo "probe: $PROBE sha256 $PIN"; echo "node: $NODE"; uname -r; } > "$OUT/meta.txt"
BAD='SError|external abort|Internal error|Unhandled|Oops|BUG:|Kernel panic|etnaviv|ff100000\.npu|ff000000|ff63c|mmu fault'

stage() {   # stage NAME ARGS...
  local name=$1; shift
  prog "axi-cpu-$name" STARTING "AXI SRAM CPU probe stage $name: $PROBE $*; out $OUT"
  sync
  "$PROBE" "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  if [ "$name" = regs ] && [ $rc -eq 3 ] && [ "$ACCEPT_PD" = 1 ]; then
    prog axi-cpu-regs NOTE "SRAM memory PD bits [21:20] = 3 (datasheet: powered down) ACCEPTED with --accept-pd (Jordan's go): NPU jobs use 0xff000000 correctly, so these bits likely don't power it"
    rc=0
  fi
  sleep 1
  klog --after-cursor "$CURSOR" -o short-monotonic > "$OUT/kernel.txt"
  if grep -qiE "$BAD" "$OUT/kernel.txt"; then
    printf '%s %s (kernel messages during the AXI SRAM CPU probe, stage %s)\n' "$(date -Is)" "$OUT" "$name" > "$KIT/runs/STOP"
    chown jordan:jordan "$KIT/runs/STOP"
    prog "axi-cpu-$name" FAILED "rc=$rc, KERNEL MESSAGES -> runs/STOP set: $(grep -iE "$BAD" "$OUT/kernel.txt" | head -1)"
    echo "290: kernel messages during stage $name -> STOP set; evidence $OUT/kernel.txt" >&2
    cat "$OUT/$name.txt"; exit 90
  fi
  if [ $rc -ne 0 ]; then
    prog "axi-cpu-$name" FAILED "rc=$rc: $(grep RESULT "$OUT/$name.txt" | tail -1)"
    cat "$OUT/$name.txt"; echo "290: stage $name rc=$rc, stopped" >&2; exit $rc
  fi
  prog "axi-cpu-$name" DONE "$(grep RESULT "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-400)"
  cat "$OUT/$name.txt"
}

stage regs regs
[ "$UNTIL" = regs ] && exit 0
stage read1 read1
[ "$UNTIL" = read1 ] && exit 0
stage rw rw
[ "$UNTIL" = rw ] && exit 0
stage bench-a73 bench --cpu 5
stage bench-a73-hog bench --cpu 5 --hog 2,3,4
stage bench-a53 bench --cpu 1
stage bench-a53-hog bench --cpu 1 --hog 2,3,4
echo "end: $(date -Is) up=$(cut -d' ' -f1 /proc/uptime)" >> "$OUT/meta.txt"
echo "290: all stages passed: $OUT"
