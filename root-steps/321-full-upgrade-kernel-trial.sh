#!/usr/bin/env bash
# 321 - install the "full upgrade" kernel 6.12.73-alta-up1 beside the running one and arm ONE trial start of it.
# Why: Jordan 2026-12-26, "let's run through this a-f" (research/axi-sram-v3-findings.md section 7, item 2).
# What the kernel adds over today's (same v2 file cache + alta_sram v5.1 source, same GCC 13, same config otherwise):
#   - CONFIG_UCLAMP_TASK + UCLAMP_TASK_GROUP: per-task / per-cgroup clock hints for the clock manager (no change until
#     something sets one).
#   - etnaviv 0001-0007 built in the tree (the exact source of today's f317fc8f module), so no out-of-tree module.
#   - g12a.cpu_clk_settle_us: the CPU clock notifiers' 100 us waits made tunable (default 100 = unchanged).
#   - its own device tree (/boot/alta-up1.dtb, loaded by its GRUB entry only): today's tree + counting-only CPU
#     counters at every boot (no root step 313 needed) + an estimated CPU energy model, with energy-aware scheduling
#     OFF at boot (sysctl.kernel.sched_energy_aware=0).
# Build: ~/Documents/AI_Projects/alta-filecache/kernel-v3-upgrade (build.sh, pc-build.sh, make-dtb.sh; README.md).
# What this step does (run): copies the image, config, System.map, device tree to /boot; unpacks the modules into
# /lib/modules/6.12.73-alta-up1 (never touches the running kernel's modules); depmod; update-initramfs -c for the new
# release only; installs /etc/grub.d/47_alta_full_upgrade; update-grub; sets alta_up_try=1 in /boot/efi/alta-trial.env.
# The next start then tries the upgrade ONCE: GRUB clears alta_up_try before starting it, so if it hangs or crashes,
# switching the board off and on starts the usual kernel (v2, as now). Nothing re-arms it. The running kernel, its
# entry, its modules and the ESP device tree are not touched.
# Run:    sudo bash root-steps/321-full-upgrade-kernel-trial.sh            (then reboot when you want to try it)
# Check:  bash root-steps/321-full-upgrade-kernel-trial.sh --check         (no root)
# Again:  sudo bash root-steps/321-full-upgrade-kernel-trial.sh --arm      (one more trial start)
# Cancel: sudo bash root-steps/321-full-upgrade-kernel-trial.sh --disarm   (next start = usual kernel)
# Revert: sudo bash root-steps/321-full-upgrade-kernel-trial.sh --remove   (takes all of it away again)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
REL=6.12.73-alta-up1
K=/home/jordan/Documents/AI_Projects/alta-filecache/kernel-v3-upgrade
IMG=$K/out/alta-up1-$REL.gz
MODS=$K/out/modules-$REL.tar.gz
DTB=$K/out-dtb/alta-up1.dtb
ENTRY=/etc/grub.d/47_alta_full_upgrade
ENV=/boot/efi/alta-trial.env
TITLE="Alta full upgrade $REL (trial)"
# pinned after the build (2026-12-26): install exactly what was built and reviewed
IMG_SHA=4baae325107e7fb42f8acbc01eef322b375cc35d22a037e5636f343f86cbdf1c
MODS_SHA=14dddf23f885eee3b41bb2f90c18b7da1086f3ae1243142418770bcb073b46a6
DTB_SHA=fb589aa4052ec415f8ded640d2bba9ae5099c0c92289a87d77a3a422e515133f
mode="${1:-run}"
sha() { sha256sum "$1" | cut -d' ' -f1; }
state() {
  echo "running: $(uname -r)"
  for f in /boot/alta-up1-$REL.gz /boot/initrd.img-$REL /boot/alta-up1.dtb $ENTRY; do
    [ -e "$f" ] && echo "present: $f" || echo "absent:  $f"
  done
  [ -d /lib/modules/$REL ] && echo "present: /lib/modules/$REL ($(du -sh /lib/modules/$REL | cut -f1))" || echo "absent:  /lib/modules/$REL"
  grep -q "menuentry '$TITLE'" /boot/grub/grub.cfg 2>/dev/null && echo "grub.cfg has the entry" || echo "grub.cfg: no entry"
  echo "trial env: $(grep -E '^alta_(up_)?try=' $ENV 2>/dev/null | tr '\n' ' ')"
  for f in "$IMG" "$MODS" "$DTB"; do [ -e "$f" ] && echo "artifact: $f $(sha "$f" | cut -c1-12)" || echo "artifact missing: $f"; done
}
if [ "$mode" = --check ]; then state; exit 0; fi
die() { "$here/scripts/progress" 321 FAILED "$*"; echo "321: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "321: run it with sudo" >&2; exit 1; }
[ "$(uname -r)" != "$REL" ] || [ "$mode" = --arm ] || [ "$mode" = --disarm ] || die "running $REL itself: boot the usual kernel first"
trap '"$here/scripts/progress" 321 FAILED "root step stopped at line $LINENO"' ERR
set -x
case "$mode" in
--arm)
  [ -e "$ENTRY" ] && [ -e /boot/initrd.img-$REL ] || die "not installed"
  grub-editenv $ENV set alta_up_try=1; sync -f $ENV
  "$here/scripts/progress" 321 DONE "armed: the next start tries $REL once"
  exit 0 ;;
--disarm)
  grub-editenv $ENV set alta_up_try=0; sync -f $ENV
  "$here/scripts/progress" 321 DONE "disarmed: the next start is the usual kernel"
  exit 0 ;;
--remove)
  "$here/scripts/progress" 321 STARTING "remove $REL: entry, /boot files, /lib/modules/$REL"
  grub-editenv $ENV set alta_up_try=0; sync -f $ENV
  rm -f "$ENTRY"
  update-grub
  rm -f /boot/alta-up1-$REL.gz /boot/config-$REL /boot/System.map-$REL /boot/initrd.img-$REL /boot/alta-up1.dtb
  [ -n "$REL" ] && rm -rf "/lib/modules/$REL"
  "$here/scripts/progress" 321 DONE "removed $REL"
  set +x; state; exit 0 ;;
run) ;;
*) echo "usage: $0 [--check|--arm|--disarm|--remove]" >&2; exit 2 ;;
esac
for v in IMG_SHA MODS_SHA DTB_SHA; do case "${!v}" in PIN_*) die "$v not pinned: the build isn't reviewed yet";; esac; done
[ "$(sha "$IMG")" = "$IMG_SHA" ] || die "image sha mismatch"
[ "$(sha "$MODS")" = "$MODS_SHA" ] || die "modules sha mismatch"
[ "$(sha "$DTB")" = "$DTB_SHA" ] || die "device tree sha mismatch"
[ ! -e /lib/modules/$REL ] || die "/lib/modules/$REL exists already: --remove first"
[ "$(df --output=avail -k / | tail -1)" -gt 1048576 ] || die "less than 1 GiB free on /"
[ -s $ENV ] || die "no $ENV (the v2 trial env file)"
grep -q 'module_blacklist=alta_sram' /etc/grub.d/46_alta_filecache_v2 || die "46_alta_filecache_v2 is not the expected entry"
"$here/scripts/progress" 321 STARTING "install $REL beside $(uname -r) and arm one trial start"
install -m 0644 "$IMG" /boot/alta-up1-$REL.gz
install -m 0644 "$K/out/config-$REL" /boot/config-$REL
install -m 0644 "$K/out/System.map-$REL" /boot/System.map-$REL
install -m 0644 "$DTB" /boot/alta-up1.dtb
# unpack below /lib/modules only: tar must never replace the /lib -> usr/lib symlink
install -d -m 0755 /lib/modules/$REL
tar -xzf "$MODS" -C /lib/modules --strip-components=2 --no-same-owner "lib/modules/$REL"
depmod -a $REL
grep -q 'kernel/drivers/gpu/drm/etnaviv/etnaviv.ko' /lib/modules/$REL/modules.dep || die "etnaviv missing from modules.dep"
update-initramfs -c -k $REL
[ -s /boot/initrd.img-$REL ] || die "no initramfs made"
install -m 0755 "$here/system/full-upgrade/47_alta_full_upgrade" "$ENTRY"
update-grub
grep -q "menuentry '$TITLE'" /boot/grub/grub.cfg || die "grub.cfg lacks the entry"
grep -q 'devicetree	/boot/alta-up1.dtb' /boot/grub/grub.cfg || die "grub.cfg lacks the devicetree line"
grub-editenv $ENV set alta_up_try=1; sync -f $ENV
set +x
"$here/scripts/progress" 321 DONE "$REL installed; the next start tries it ONCE (alta_up_try=1). Undo: --remove"
state
echo "Done. Reboot when you want to try $REL; if it hangs, switch off and on: the usual kernel starts."
