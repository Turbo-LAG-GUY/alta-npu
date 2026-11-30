#!/bin/bash
# 297-axi-sram-at-boot.sh (2026-11-30) - module alta_sram v4 (automatic split) loaded at every boot, /dev/alta-sram for jordan.
# Jordan, 2026-11-30: "make that automatic" (the dynamic per-process SRAM allocation) + an AXI SRAM monitor app.
#
# What it does:
#   1. installs research/axi-sram-cpu/module/alta_sram-v4-040359f3.ko as /lib/modules/$(uname -r)/updates/alta/alta_sram.ko
#      + depmod -a (this kernel only: a new kernel needs a rebuild of the module, nothing breaks without it)
#   2. /etc/modules-load.d/alta-sram.conf (load at boot), /etc/modprobe.d/alta-sram.conf (npu_kib=512: the NPU floor)
#   3. /etc/udev/rules.d/71-alta-sram.rules: /dev/alta-sram owned by jordan, mode 0600 (udevadm control --reload; no trigger)
#   4. loads it now (modprobe) and checks /dev/alta-sram + the clients listing
# Why safe: etnaviv's AXI SRAM buffers (patch 0005) don't request the memory region, so the load order at boot doesn't
#   matter (296 loaded it after etnaviv). With today's default Teflon (claim builds 65725718 / 319b88c5, NPU-proven with
#   the module in 295) an NPU program claims the whole SRAM whenever no CPU/GPU allocation exists - always, until a
#   CPU/GPU program uses it - so NPU plans stay exactly as today. Older Teflon builds still work (npu-run warns).
#   The automatic Teflon builds (e10bd44a-auto / 63d07d5a-columns-auto) are NOT made default here: they need an NPU ladder.
# Run:    sudo bash ~/alta-npu/root-steps/297-axi-sram-at-boot.sh        (--check: no root, pre-flight only)
# Revert: sudo rm /etc/modules-load.d/alta-sram.conf /etc/modprobe.d/alta-sram.conf /etc/udev/rules.d/71-alta-sram.rules \
#           /lib/modules/$(uname -r)/updates/alta/alta_sram.ko && sudo depmod -a && sudo rmmod alta_sram
set -uo pipefail
KIT=/home/jordan/alta-npu
SRC=$KIT/research/axi-sram-cpu/module/alta_sram-v4-040359f3.ko
PIN=040359f3e8f4d5077c1e2d5fba21af80bcd7f104ec75b74ba4665f9610d74265
KREL=$(uname -r)
DST=/lib/modules/$KREL/updates/alta/alta_sram.ko
MODE=run
case "${1:-}" in --check) MODE=check ;; '') ;; *) echo "297: unknown argument: $1" >&2; exit 2 ;; esac
die()  { echo "297: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
[ -f "$SRC" ] && [ "$(sha256sum < "$SRC" | cut -d' ' -f1)" = $PIN ] || die "module missing or not the pinned v4: $SRC"
[ "$(modinfo -F vermagic "$SRC" | cut -d' ' -f1)" = "$KREL" ] || die "module not built for $KREL"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set"
journalctl -k -b 0 --no-pager -q | grep -qiE 'SError|external abort' && die "this boot logged an SError / external abort"
if [ -d /sys/module/alta_sram ]; then
  [ -r /sys/module/alta_sram/parameters/npu_reserved_kib ] || die "an older alta_sram is loaded: sudo rmmod alta_sram first"
fi
echo "297: pre-flight OK (kernel $KREL)"
[ "$MODE" = check ] && { echo "297: --check done, nothing touched"; exit 0; }
[ "$(id -u)" -eq 0 ] || die "run with sudo (or --check)"

prog axi-sram-boot STARTING "install alta_sram v4 ($PIN) at boot: $DST, modules-load.d, modprobe.d npu_kib=512, udev 71-alta-sram.rules"
install -D -m 0644 "$SRC" "$DST"
depmod -a "$KREL"
printf '# alta: AXI SRAM allocator, automatic split NPU / CPU / GPU (~/alta-npu/research/axi-sram-cpu, root step 297)\nalta_sram\n' \
  > /etc/modules-load.d/alta-sram.conf
printf '# alta: npu_kib = the NPU floor, the bottom KiB of the 1 MiB AXI SRAM only NPU programs use (root step 297)\noptions alta_sram npu_kib=512\n' \
  > /etc/modprobe.d/alta-sram.conf
printf '# alta: /dev/alta-sram (AXI SRAM allocator, root step 297) for jordan\nKERNEL=="alta-sram", OWNER="jordan", GROUP="jordan", MODE="0600"\n' \
  > /etc/udev/rules.d/71-alta-sram.rules
udevadm control --reload
[ -d /sys/module/alta_sram ] || modprobe alta_sram
for i in $(seq 50); do [ -c /dev/alta-sram ] && [ "$(stat -c %U /dev/alta-sram)" = jordan ] && break; sleep 0.1; done
OWN=$(stat -c '%U %a' /dev/alta-sram 2>/dev/null)
[ "$OWN" = "jordan 600" ] || { chown jordan:jordan /dev/alta-sram; echo "297: udev rule not applied yet (owner was '$OWN'); chowned for this boot"; }
modinfo -n alta_sram
cat /sys/module/alta_sram/parameters/npu_kib /sys/class/misc/alta-sram/clients
journalctl -k -b 0 --no-pager -q | grep 'alta_sram: v4' | tail -1
prog axi-sram-boot DONE "alta_sram v4 loaded ($(stat -c '%U %a' /dev/alta-sram) /dev/alta-sram, floor $(cat /sys/module/alta_sram/parameters/npu_kib) KiB) and loaded at every boot"
echo "297: done"
