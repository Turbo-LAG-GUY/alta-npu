#!/usr/bin/env bash
# 319 - turn off etnaviv's legacy whole-SRAM path (axi_sram=N) now and at every boot: closes the AXI SRAM hole.
# Why: Jordan 2026-12-26, "let's run through this a-f" over research/axi-sram-v3-findings.md section 7, item 1.
# With axi_sram=Y any program that can open the NPU can ask etnaviv for a buffer covering all 1 MiB and have the NPU
# read or overwrite the CPU/GPU part (the file cache's copies, Alta Chat's read-out buffers, later code or page
# tables). Since 2026-12-25 every live NPU user (kit 45cefc27, strips 0ca1ad78, the upscaler scripts, Alta Chat's
# -npuiso engines) takes its own share through alta_sram v5 (reserve + dma-buf export) and never uses this path.
# What it does: replaces /etc/modprobe.d/alta-etnaviv-axi-sram.conf (root step 160: axi_sram=1) with
# system/alta-etnaviv-axi-sram-off.conf (axi_sram=0) and writes N to /sys/module/etnaviv/parameters/axi_sram.
# Effect: new legacy buffers are refused (ENODEV); a program already holding one keeps it until it exits. Old pinned
# Teflon builds (kit e10bd44a, strips 0ef17dbd, upscaler 231ab7b4 / 4ab532ed / 485b4624 / 63d07d5a, old engine
# binaries) then keep their tensors in RAM: correct results, slower. No NPU job is run by this step.
# Run:    sudo bash root-steps/319-npu-legacy-sram-path-off.sh          (no reboot needed)
# Check:  bash root-steps/319-npu-legacy-sram-path-off.sh --check       (no root: prints the state)
# Revert: sudo bash root-steps/319-npu-legacy-sram-path-off.sh --revert (back to root step 160: axi_sram=1)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
P=/sys/module/etnaviv/parameters/axi_sram
X=/sys/module/alta_sram/parameters/npu_exports
CONF=/etc/modprobe.d/alta-etnaviv-axi-sram.conf
mode="${1:-run}"
state() {
  echo "etnaviv axi_sram now: $(cat "$P" 2>/dev/null || echo absent)"
  echo "$CONF: $(grep -v '^#' "$CONF" 2>/dev/null | tr '\n' ' ' || echo absent)"
  echo "alta_sram exports (v5+): $(cat "$X" 2>/dev/null || echo 'absent: NOT v5')"
  echo "modprobe would load etnaviv with: $(modprobe --show-depends etnaviv 2>/dev/null | grep -o 'axi_sram=[0-9]' | tr '\n' ' ')"
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 319 FAILED "$*"; echo "319: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "319: run it with sudo" >&2; exit 1; }
[ -e "$P" ] || die "no $P: the loaded etnaviv has no legacy SRAM path"
trap '"$here/scripts/progress" 319 FAILED "root step stopped at line $LINENO"' ERR
set -x
if [ "$mode" = --revert ]; then
  "$here/scripts/progress" 319 STARTING "revert: back to axi_sram=1 (root step 160) now and at boot"
  install -m 0644 "$here/system/alta-etnaviv-axi-sram.conf" "$CONF"
  echo 1 > "$P"
  [ "$(cat "$P")" = Y ] || die "axi_sram did not read back as Y"
  "$here/scripts/progress" 319 DONE "reverted: axi_sram=Y now and at boot ($CONF = root step 160's)"
  state; exit 0
fi
[ "$mode" = run ] || { echo "usage: $0 [--check|--revert]" >&2; exit 2; }
[ -e "$X" ] || die "alta_sram v5+ is not loaded ($X missing): NPU programs would lose the SRAM entirely"
"$here/scripts/progress" 319 STARTING "legacy whole-SRAM path off: $CONF -> axi_sram=0, live switch -> N"
install -m 0644 "$here/system/alta-etnaviv-axi-sram-off.conf" "$CONF"
echo 0 > "$P"
[ "$(cat "$P")" = N ] || die "axi_sram did not read back as N"
case "$(modprobe --show-depends etnaviv)" in
  *axi_sram=0*) ;;
  *) die "modprobe does not pick up axi_sram=0 from $CONF" ;;
esac
set +x
"$here/scripts/progress" 319 DONE "legacy whole-SRAM path off now and at every boot (axi_sram=N via $CONF). Undo: --revert"
state
echo "Done: etnaviv's whole-SRAM buffer is refused now and at every boot. No reboot needed."
