#!/bin/bash
# Make the full-upgrade kernel's device tree: the board's own (the ESP copy u-boot loads = the live tree apart from
# /chosen, checked 2026-12-26) plus
#   - /alta-cpu-pmu: compatible "arm,armv8-pmuv3" with NO interrupts = root step 313's counting-only CPU counters,
#     now at every boot of this kernel. No interrupts on purpose: the G12B ORs each cluster's PMU interrupts into one
#     SPI and the upstream PMU driver can't use shared interrupts, so sampling isn't possible (linux-arm-kernel,
#     2021-10, "Enable PMU counters for Khadas VIM3"; 2022-02, "add pmu to amlogic meson sm1").
#   - dynamic-power-coefficient on each CPU: A53 110, A73 550, from hi3660.dtsi (the same A53 + A73 pair with the same
#     capacity-dmips-mhz 592 / 1024). Estimates: this board has no power sensor. Registers an energy model; energy-aware
#     scheduling stays off at boot (sysctl.kernel.sched_energy_aware=0 in the GRUB entry) until an A/B says otherwise.
#     Thermal uses step_wise here, so throttling doesn't change.
# The stale /chosen properties of the ESP copy are removed (the EFI stub writes /chosen at every boot).
# Only the GRUB entry of the upgrade kernel loads this file ("devicetree"); the other entries keep u-boot's tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
in=${1:-/boot/efi/dtb/amlogic/meson-g12b-a311d-libretech-cc.dtb}
out=$here/out-dtb/alta-up1.dtb
mkdir -p "$here/out-dtb"
cp "$in" "$out.tmp"
for p in bootargs linux,uefi-mmap-size linux,uefi-mmap-start linux,uefi-mmap-desc-size linux,uefi-mmap-desc-ver \
	 linux,uefi-system-table linux,initrd-start linux,initrd-end kaslr-seed rng-seed; do
	fdtget "$out.tmp" /chosen "$p" > /dev/null 2>&1 && fdtput -d "$out.tmp" /chosen "$p"
done
fdtput -c "$out.tmp" /alta-cpu-pmu
fdtput -t s "$out.tmp" /alta-cpu-pmu compatible "arm,armv8-pmuv3"
for c in cpu@0 cpu@1; do
	[ "$(fdtget "$out.tmp" /cpus/$c compatible)" = "arm,cortex-a53" ] || { echo "/cpus/$c is not an A53" >&2; exit 1; }
	fdtput -t u "$out.tmp" /cpus/$c dynamic-power-coefficient 110
done
for c in cpu@100 cpu@101 cpu@102 cpu@103; do
	[ "$(fdtget "$out.tmp" /cpus/$c compatible)" = "arm,cortex-a73" ] || { echo "/cpus/$c is not an A73" >&2; exit 1; }
	fdtput -t u "$out.tmp" /cpus/$c dynamic-power-coefficient 550
done
mv "$out.tmp" "$out"
dtc -I dtb -O dts -s "$in" 2>/dev/null | grep -v phandle > "$here/out-dtb/esp.dts"
dtc -I dtb -O dts -s "$out" 2>/dev/null | grep -v phandle > "$here/out-dtb/alta-up1.dts"
diff "$here/out-dtb/esp.dts" "$here/out-dtb/alta-up1.dts" > "$here/out-dtb/changes.diff" || true
(cd "$here/out-dtb" && sha256sum alta-up1.dtb > alta-up1.dtb.sha256)
cat "$here/out-dtb/changes.diff"
echo "made $out"
