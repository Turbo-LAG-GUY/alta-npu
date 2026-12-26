#!/usr/bin/env bash
# 314 - AXI SRAM v5 kernel: NPU programs can be limited to their own share of the SRAM (security fix, part 1 of 2).
# Replaces /boot/alta-filecache-v2-6.12.73-g6b2d05eda916.gz, the image the boot entry 46_alta_filecache_v2 starts,
#   with the same kernel plus alta_sram v5, and keeps the old image as <image>.pre-v5. No boot-menu, initrd or module
#   change (same release 6.12.73-g6b2d05eda916, same modules). Takes effect at the next start.
# What v5 adds (research/npu-sram-isolation/DESIGN.md; source alta-filecache/kernel-v2-npuiso/npu-export.patch):
#   - an NPU program can export its own reservation as a dma-buf of exactly [0, granted). The npuiso Teflon builds
#     give etnaviv that buffer instead of its whole-SRAM one, so the NPU can only reach the program's own share. The
#     range stays the NPU's until the dma-buf is gone, even if the program trims or closes its reservation.
#   - freed SRAM is zeroed: a CPU/GPU allocation before anyone else can get the space, NPU space as soon as no NPU
#     holder covers it (the 512 KiB floor included), so one program's data never reaches the next.
#   Everything else is v4 + the v2 file cache, unchanged (same ioctls, filecache_version 2).
# Why: etnaviv's AXI SRAM buffer is always the whole 1 MiB, so any program that can open the NPU can have the NPU
#   overwrite the CPU/GPU half; with page tables or code there that is a way to take over the board, and xrdp is
#   reachable from the internet. Jordan 2026-12-24: "etnaviv has to be limited to each process's own share first."
# Not closed by this step alone: etnaviv still offers its whole-SRAM buffer (axi_sram=Y, root step 160) to programs
#   that ask for it, and today's Teflon libraries do. Next: the NPU ladder with the npuiso libraries (needs Jordan's
#   OK), then a step that sets axi_sram=N at boot.
# Tested: QEMU, test/npuiso_test T1-T8 (incl. a 20 s random stress) + the v2 file-cache suite: PASS
#   (alta-filecache/kernel-v2-npuiso/test/results/2026-12-24-qemu-npuiso-fix1-pc.log). Built on the x86 PC with the
#   board's exact GCC 13.3.0-6ubuntu2~24.04.2 + binutils 2.42; every object byte-identical to a board build apart from
#   the version banner, embedded config and timestamps (kernel-v2-npuiso/pc-compare/README.md).
# Risk: low-moderate (a new kernel image; the allocator change is small and tested, the rest is the v2 kernel).
#   If the board doesn't come up, switch it off and on: GRUB's alta_try way back starts the old 'Alta Night Light +
#   AXI SRAM' kernel. Then run this step with --revert and reboot to get the v2 kernel back.
#   A Teflon build that uses the SRAM without a reservation (claim-only builds that fell back to the floor, mesa-llm with
#   ETNA_ML_AXI_SRAM set) can now see its tensors zeroed when another NPU program ends mid-run: wrong results for that
#   run, never a hang. Such programs are already overwritten by any reserving NPU program today.
# Run:    sudo bash ~/alta-npu/root-steps/314-alta-sram-v5-npu-isolation.sh       then reboot
#         bash ~/alta-npu/root-steps/314-alta-sram-v5-npu-isolation.sh --check    (no root: pre-flight only)
# Revert: sudo bash ~/alta-npu/root-steps/314-alta-sram-v5-npu-isolation.sh --revert   then reboot
# After the reboot: journalctl -k | grep 'alta_sram: v5'   and   cat /sys/module/alta_sram/parameters/npu_exports  (0)
set -uo pipefail
KIT=/home/jordan/alta-npu
SRC=/home/jordan/Documents/AI_Projects/alta-filecache/kernel-v2-npuiso/alta-filecache-v2-npuiso-v5-755203ce-Image.gz
PIN_NEW=755203ce86e1a6c25ae531bd7e76304a345498a351234752cea2b51d23cefd97
PIN_V2=20a302d65495e9bfbc96d96e59e0c5e18e63350df4ff9a2b8b206a8ec4ff6e20   # the v2 image installed 2026-12-07
REL=6.12.73-g6b2d05eda916
IMAGE=/boot/alta-filecache-v2-$REL.gz
BACKUP=$IMAGE.pre-v5
ENTRY=/etc/grub.d/46_alta_filecache_v2
ENV=/boot/efi/alta-trial.env
MODE=run
case "${1:-}" in
  --check) MODE=check ;;
  --revert) MODE=revert ;;
  "") ;;
  *) echo "314: unknown argument: $1" >&2; exit 2 ;;
esac
die()  { echo "314: REFUSED: $*" >&2; exit 1; }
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
  [ -f "$BACKUP" ] && [ "$(sha "$BACKUP")" = "$PIN_V2" ] || die "no backup $BACKUP with the v2 image's sha256"
  [ "$NOW" = "$PIN_V2" ] && { echo "314: the v2 image is already in place: nothing to revert"; exit 0; }
  put "$BACKUP" || { prog 314 FAILED "revert: copying $BACKUP over $IMAGE failed"; exit 1; }
  prog 314 NOTE "reverted: $IMAGE is the v2 image again (sha ${PIN_V2:0:8}); reboot to start it"
  echo "314: reverted. Reboot to start the v2 kernel."
  exit 0
fi
[ -f "$SRC" ] && [ "$(sha "$SRC")" = "$PIN_NEW" ] || die "image missing or sha256 differs from the pin: $SRC"
gzip -t "$SRC" || die "$SRC is not a good gzip file"
[ "$NOW" = "$PIN_NEW" ] && { echo "314: v5 is already installed in $IMAGE (reboot to start it if you haven't)"; exit 0; }
[ "$NOW" = "$PIN_V2" ] || die "$IMAGE is neither the v2 image nor v5 (sha ${NOW:0:8}): stopping"
if [ -e "$BACKUP" ] && [ "$(sha "$BACKUP")" != "$PIN_V2" ]; then die "$BACKUP exists and is not the v2 image"; fi
grep -qa '^alta_try=1' "$ENV" 2>/dev/null || echo "314: NOTE: $ENV doesn't say alta_try=1: the way back to the old kernel isn't armed"
systemctl is-enabled --quiet alta-trial-rearm.timer || echo "314: NOTE: alta-trial-rearm.timer isn't enabled"
echo "314: pre-flight OK (kernel $REL, $IMAGE = v2 ${PIN_V2:0:8}, new image ${PIN_NEW:0:8})"
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo"

# ---- install ----
prog 314 STARTING "AXI SRAM v5 kernel (NPU export + freed space zeroed): ${PIN_NEW:0:8} over $IMAGE, backup $BACKUP"
if [ ! -e "$BACKUP" ]; then
  cp -p "$IMAGE" "$BACKUP" && sync "$BACKUP" && [ "$(sha "$BACKUP")" = "$PIN_V2" ] ||
    { rm -f "$BACKUP"; prog 314 FAILED "backup of $IMAGE failed, nothing changed"; exit 1; }
fi
if ! put "$SRC"; then
  if put "$BACKUP"; then
    prog 314 FAILED "installing the v5 image failed; the v2 image is back in place"
  else
    prog 314 FAILED "installing the v5 image failed AND putting the v2 image back failed: run --revert before rebooting"
  fi
  exit 1
fi
prog 314 DONE "v5 image ${PIN_NEW:0:8} in $IMAGE (v2 kept as $BACKUP); reboot to start it; check: journalctl -k | grep 'alta_sram: v5'"
echo "314: installed. Reboot to start it. If the board doesn't come up, switch it off and on (the old kernel starts),"
echo "     then: sudo bash $0 --revert"
