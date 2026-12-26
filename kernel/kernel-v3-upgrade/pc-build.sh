#!/bin/bash
# Build the full-upgrade kernel (build.sh) on the x86 PC: Ubuntu's aarch64-linux-gnu-gcc-13 (the board kernel's GCC),
# from the PC's copy of the configured tree ~/kernel-patch/lc-kernel-src. The tree copy and objects live in the PC's
# RAM (/dev/shm/alta-up1, ~6 GB, deleted afterwards): the PC's root disk is 98% full. nice -n 19.
# Sends only patches/scripts/sources to ~/alta-kbuild-stage (never the PC's own ~/alta-npu); copies out/ back here.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pc=${PC:-jordan@192.168.1.172}
st=alta-kbuild-stage
ssh_() { ssh -o BatchMode=yes "$pc" "$@"; }
ssh_ "mkdir -p $st/alta-filecache/kernel-v2 $st/alta-filecache/kernel-v2-npuiso $st/alta-filecache/kernel-v3-upgrade \
  $st/alta-npu/research/axi-sram-cpu/module $st/alta-npu/patches/etnaviv-reset-keepon $st/alta-npu/patches/etnaviv-axi-sram \
  $st/alta-npu/patches/etnaviv-job-limit"
r() { rsync -a -e 'ssh -o BatchMode=yes' "$@"; }
r "$here"/../kernel-v2/{mm.patch,alta_filecache.h,allocator.patch,buffered-read.inc} "$pc:$st/alta-filecache/kernel-v2/"
r "$here"/../kernel-v2-npuiso/npu-export.patch "$pc:$st/alta-filecache/kernel-v2-npuiso/"
r "$here"/{build.sh,clk-g12a-settle.patch} "$pc:$st/alta-filecache/kernel-v3-upgrade/"
r "$HOME"/alta-npu/research/axi-sram-cpu/module/{alta_sram.c,alta_sram_uapi.h} "$pc:$st/alta-npu/research/axi-sram-cpu/module/"
for d in etnaviv-reset-keepon etnaviv-axi-sram etnaviv-job-limit; do
	r "$HOME"/alta-npu/patches/$d/*.patch "$pc:$st/alta-npu/patches/$d/"
done
# the out-of-tree rtw88 WiFi driver: sources only (no keys, objects or git history)
ssh_ "mkdir -p $st/rtw88"
r --delete --exclude='.git' --exclude='*.pem' --exclude='*.p12' --exclude='*.o' --exclude='*.ko' --exclude='*.mod' \
  --exclude='*.mod.c' --exclude='.*.cmd' --exclude='firmware/' --exclude='Module.symvers' --exclude='modules.order' \
  "$HOME/rtw88/" "$pc:$st/rtw88/"
start=$(date +%s)
rc=0
ssh_ "cd $st/alta-filecache/kernel-v3-upgrade && rm -rf /dev/shm/alta-up1 && WORK=/dev/shm/alta-up1 ALTA_NPU=\$HOME/$st/alta-npu \
  JOBS=\$(nproc) NM=aarch64-linux-gnu-nm STRIP=aarch64-linux-gnu-strip EXT_RTW88=\$HOME/$st/rtw88 KMAKE_ARGS='ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- CC=aarch64-linux-gnu-gcc-13' \
  nice -n 19 ./build.sh > build.log 2>&1; rc=\$?; tail -8 build.log; rm -rf /dev/shm/alta-up1; exit \$rc" || rc=$?
echo "PC build took $(( $(date +%s) - start )) s, exit $rc"
scp -q -o BatchMode=yes "$pc:$st/alta-filecache/kernel-v3-upgrade/build.log" "$here/build.log" || true
[ "$rc" = 0 ] || exit "$rc"
rm -rf "$here/out.tmp"
scp -q -r -o BatchMode=yes "$pc:$st/alta-filecache/kernel-v3-upgrade/out" "$here/out.tmp"
(cd "$here/out.tmp" && sha256sum -c SHA256SUMS)
rm -rf "$here/out"
mv "$here/out.tmp" "$here/out"
echo "artifacts in $here/out"
