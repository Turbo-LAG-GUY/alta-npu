#!/usr/bin/env bash
# 317 - AXI SRAM v5.1 kernel: the SRAM is cleared at every start (the last boot's data must not reach the next user).
# Replaces /boot/alta-filecache-v2-6.12.73-g6b2d05eda916.gz (entry 46_alta_filecache_v2's image, v5 since step 314)
#   with v5 + one change, and keeps the v5 image as <image>.pre-v5-1. No boot-menu, initrd or module change. Takes
#   effect at the next start. The v2 image from before step 314 stays in <image>.pre-v5.
# What changes: alta_sram zeroes the whole 1 MiB once at start, right after it claims the SRAM and before its device
#   exists (no program, file cache or NPU can reach the SRAM before that; etnaviv is a module, loaded later). The boot
#   line becomes "alta_sram: v5 automatic split + NPU export (freed space zeroed, cleared at start)".
# Numbering: written as 315, which 315-fuse-user-allow-other.sh already had; Jordan ran it as 315 on 2026-12-25
#   17:18 (PROGRESS.md lines "315 | ... AXI SRAM v5.1"), renamed to 317 right after (316 is the FPGA store eject).
# Why: found 2026-12-25 right after the first v5 boot: `npuiso_test zero` read 515,653 non-zero bytes in [0, 512 KiB),
#   the NPU's floor, with nothing reserved since the start: the SRAM keeps its contents across a reboot (or the boot
#   firmware writes it), and v5 zeroes only what is freed. The first NPU program after a reboot could read what the
#   last boot's NPU programs left there (e.g. Alta Chat or upscaler tensors). Part of Jordan's 2026-12-24 security fix.
# Tested: QEMU with the emulated SRAM pre-filled with 0xa5 by QEMU's loader device: zero check at boot PASS,
#   npuiso_test T1-T8 PASS, zero check after PASS (alta-filecache/kernel-v2-npuiso/test/results/2026-12-25-qemu-v5.1-
#   clear.log); the v5 image as control FAILS the same check (1,048,576 bytes left, ...-qemu-v5-control.log); the full
#   run with the v2 file-cache suite: ...-qemu-v5.1-full.log. Built on the x86 PC (same compiler as the board, see
#   kernel-v2-npuiso/pc-compare/README.md); source kernel-v2-npuiso/npu-export.patch.
# Risk: low (one memset of the SRAM at start on top of the v5 kernel that is running now). If the board doesn't come
#   up, switch it off and on: GRUB's alta_try way back starts the old 'Alta Night Light + AXI SRAM' kernel; then run
#   this step with --revert (puts v5 back) and reboot.
# Not in this step: turning off etnaviv's whole-SRAM buffer (axi_sram=N). That needs Jordan's decision first: every
#   Teflon build without the isolation change (kit e10bd44a, strips 0ef17dbd, the upscaler's 231ab7b4 / 4ab532ed /
#   485b4624 / 63d07d5a) would then keep its tensors in RAM (correct, slower).
# Run:    sudo bash ~/alta-npu/root-steps/317-alta-sram-v5-1-clear-at-start.sh       then reboot
#         bash ~/alta-npu/root-steps/317-alta-sram-v5-1-clear-at-start.sh --check    (no root: pre-flight only)
# Revert: sudo bash ~/alta-npu/root-steps/317-alta-sram-v5-1-clear-at-start.sh --revert   then reboot
# After the reboot: journalctl -k | grep 'cleared at start'   and (no NPU):
#   ~/Documents/AI_Projects/alta-filecache/kernel-v2-npuiso/test/npuiso_test zero   (expect PASS)
set -uo pipefail
KIT=/home/jordan/alta-npu
SRC=/home/jordan/Documents/AI_Projects/alta-filecache/kernel-v2-npuiso/alta-filecache-v2-npuiso-Image.gz
PIN_NEW=9c410f0e089216c157eb750680ba281bee1e2da67ef35691b9436ecc77bccf9b
PIN_V5=755203ce86e1a6c25ae531bd7e76304a345498a351234752cea2b51d23cefd97   # installed by step 314
REL=6.12.73-g6b2d05eda916
IMAGE=/boot/alta-filecache-v2-$REL.gz
BACKUP=$IMAGE.pre-v5-1
ENTRY=/etc/grub.d/46_alta_filecache_v2
ENV=/boot/efi/alta-trial.env
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  --revert) MODE=revert ;;
  "") ;;
  *) echo "317: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "317: REFUSED: $*" >&2; exit 1; }
prog() { "$KIT/scripts/progress" "$@"; }
sha()  { sha256sum < "$1" | cut -d' ' -f1; }
put()  {  # put FILE: copy it over $IMAGE in one rename, then check the copy
  install -m 0644 "$1" "$IMAGE.new" && sync "$IMAGE.new" && mv -T "$IMAGE.new" "$IMAGE" && sync -f /boot && cmp -s "$1" "$IMAGE"
}

# ---- pre-flight ----
[ "$(uname -r)" = "$REL" ] || die "running $(uname -r), this step is for $REL"
[ -f "$IMAGE" ] || die "$IMAGE missing"
grep -qF "$IMAGE" "$ENTRY" 2>/dev/null || die "$ENTRY doesn't start $IMAGE"
[ -e "$KIT/runs/STOP" ] && die "runs/STOP is set ($(head -1 "$KIT/runs/STOP"))"
NOW=$(sha "$IMAGE")
if [ "$MODE" = revert ]; then
  [ "$(id -u)" = 0 ] || die "run with sudo"
  [ -f "$BACKUP" ] && [ "$(sha "$BACKUP")" = "$PIN_V5" ] || die "no backup $BACKUP with the v5 image's sha256"
  [ "$NOW" = "$PIN_V5" ] && { echo "317: the v5 image is already in place: nothing to revert"; exit 0; }
  put "$BACKUP" || { prog 317 FAILED "revert: copying $BACKUP over $IMAGE failed"; exit 1; }
  prog 317 NOTE "reverted: $IMAGE is the v5 image again (sha ${PIN_V5:0:8}); reboot to start it"
  echo "317: reverted. Reboot to start the v5 kernel."
  exit 0
fi
[ -f "$SRC" ] && [ "$(sha "$SRC")" = "$PIN_NEW" ] || die "image missing or sha256 differs from the pin: $SRC"
gzip -t "$SRC" || die "$SRC is not a good gzip file"
[ "$NOW" = "$PIN_NEW" ] && { echo "317: v5.1 is already installed in $IMAGE (reboot to start it if you haven't)"; exit 0; }
[ "$NOW" = "$PIN_V5" ] || die "$IMAGE is neither the v5 image (step 314) nor v5.1 (sha ${NOW:0:8}): stopping"
if [ -e "$BACKUP" ] && [ "$(sha "$BACKUP")" != "$PIN_V5" ]; then die "$BACKUP exists and is not the v5 image"; fi
grep -qa '^alta_try=1' "$ENV" 2>/dev/null || echo "317: NOTE: $ENV doesn't say alta_try=1: the way back to the old kernel isn't armed"
systemctl is-enabled --quiet alta-trial-rearm.timer || echo "317: NOTE: alta-trial-rearm.timer isn't enabled"
echo "317: pre-flight OK (kernel $REL, $IMAGE = v5 ${PIN_V5:0:8}, new image ${PIN_NEW:0:8})"
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo"

# ---- install ----
prog 317 STARTING "AXI SRAM v5.1 kernel (SRAM cleared at start): ${PIN_NEW:0:8} over $IMAGE, backup $BACKUP"
if [ ! -e "$BACKUP" ]; then
  cp -p "$IMAGE" "$BACKUP" && sync "$BACKUP" && [ "$(sha "$BACKUP")" = "$PIN_V5" ] ||
    { rm -f "$BACKUP"; prog 317 FAILED "backup of $IMAGE failed, nothing changed"; exit 1; }
fi
if ! put "$SRC"; then
  if put "$BACKUP"; then
    prog 317 FAILED "installing the v5.1 image failed; the v5 image is back in place"
  else
    prog 317 FAILED "installing the v5.1 image failed AND putting the v5 image back failed: run --revert before rebooting"
  fi
  exit 1
fi
prog 317 DONE "v5.1 image ${PIN_NEW:0:8} in $IMAGE (v5 kept as $BACKUP); reboot to start it; check: journalctl -k | grep 'cleared at start'"
echo "317: installed. Reboot to start it. If the board doesn't come up, switch it off and on (the old kernel starts),"
echo "     then: sudo bash $0 --revert"
