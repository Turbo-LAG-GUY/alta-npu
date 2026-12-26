#!/bin/bash
# Build the "full upgrade" kernel (2026-12-26, ~/alta-npu/research/axi-sram-v3-findings.md section 7 item 2):
# today's image (v2 file cache + alta_sram v5.1 NPU isolation, the same steps as ../kernel-v2-npuiso/build.sh) plus
#   - CONFIG_UCLAMP_TASK + CONFIG_UCLAMP_TASK_GROUP (per-task / per-cgroup clock hints; no change until used: RT tasks
#     already get the top clock without uclamp, and uclamp's RT default keeps that)
#   - etnaviv patches 0001-0007 applied in the tree (the f317fc8f module's exact source), so the new release needs no
#     out-of-tree etnaviv
#   - clk-g12a-settle.patch: the CPU clock notifiers' 100 us waits become g12a.cpu_clk_settle_us (default 100)
#   - a new release name, 6.12.73-alta-up1, so its modules live beside the running kernel's (uclamp changes the
#     scheduler's data layout: modules must not be shared between the two)
# Builds Image, all modules and installs the modules into out/ (stripped). Installs nothing on the system.
# EXT_RTW88=<dir>: also build the out-of-tree rtw88 WiFi driver there (the USB WiFi needs its rtw_8821cu).
# WORK=<dir> keeps the tree copy (default ./build-tree). Cross build (pc-build.sh):
#   KMAKE_ARGS='ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- CC=aarch64-linux-gnu-gcc-13'
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
v2=$here/../kernel-v2
npuiso=$here/../kernel-v2-npuiso
src=${KERNEL_SRC:-"$HOME/kernel-patch/lc-kernel-src"}
alta=${ALTA_NPU:-"$HOME/alta-npu"}
allocator=$alta/research/axi-sram-cpu/module
LV=-alta-up1
base=$(make -s -C "$src" kernelversion)
release=$base$LV
WORK=${WORK:-$here/build-tree}
mkdir -p "$WORK"
tree=$WORK/linux
[[ -d $tree ]] || rsync -a --exclude=/.git "$src/" "$tree/"
# put back every file a patch touches, so a kept tree rebuilds quickly and patches always apply to clean files
for f in mm/{filemap,page-writeback,truncate,migrate}.c drivers/misc/Makefile drivers/clk/meson/g12a.c; do
	cp "$src/$f" "$tree/$f"
done
rsync -a --delete --exclude='*.o' --exclude='.*.cmd' --exclude='*.ko' --exclude='*.mod*' \
	"$src/drivers/gpu/drm/etnaviv/" "$tree/drivers/gpu/drm/etnaviv/"
rm -rf "$tree/drivers/misc/alta-filecache"
cd "$tree"

# 1. today's image: v2 file cache + alta_sram v5.1 (as ../kernel-v2-npuiso/build.sh)
patch --batch --fuzz=0 -p1 < "$v2/mm.patch"
cp "$v2/alta_filecache.h" include/linux/
install -d drivers/misc/alta-filecache
cp "$allocator"/{alta_sram.c,alta_sram_uapi.h} "$v2/buffered-read.inc" drivers/misc/alta-filecache/
patch --batch --fuzz=0 -d drivers/misc/alta-filecache -p1 < "$v2/allocator.patch"
patch --batch --fuzz=0 -d drivers/misc/alta-filecache -p1 < "$npuiso/npu-export.patch"
echo 'obj-y += alta-filecache/' >> drivers/misc/Makefile
echo 'obj-y += alta_sram.o' > drivers/misc/alta-filecache/Makefile

# 2. etnaviv 0001-0007 in the tree (the out-of-tree build's Kbuild/Makefile.outoftree would override the Makefile)
rm -f drivers/gpu/drm/etnaviv/Kbuild drivers/gpu/drm/etnaviv/Makefile.outoftree
for p in "$alta"/patches/etnaviv-reset-keepon/000[1-4]-*.patch "$alta"/patches/etnaviv-axi-sram/0005-*.patch \
	 "$alta"/patches/etnaviv-job-limit/000[67]-*.patch; do
	patch --batch --fuzz=0 -p1 < "$p"
done

# 3. the CPU clock settle wait, tunable
patch --batch --fuzz=0 -p1 < "$here/clk-g12a-settle.patch"

# 4. config: uclamp, fixed release name
read -ra kmake <<< "${KMAKE_ARGS:-}"
scripts/config --file .config -e UCLAMP_TASK -e UCLAMP_TASK_GROUP --set-val UCLAMP_BUCKETS_COUNT 5 \
	-d LOCALVERSION_AUTO --set-str LOCALVERSION ""
make "${kmake[@]}" olddefconfig
for c in CONFIG_UCLAMP_TASK=y CONFIG_UCLAMP_TASK_GROUP=y CONFIG_ENERGY_MODEL=y CONFIG_ARM_PMUV3=y CONFIG_DRM_ETNAVIV=m \
	 CONFIG_COMMON_CLK_G12A=y CONFIG_CPU_FREQ_GOV_SCHEDUTIL=y; do
	grep -qx "$c" .config || { echo "config lacks $c" >&2; exit 1; }
done

make -j"${JOBS:-3}" "${kmake[@]}" LOCALVERSION="$LV" Image modules
test "$(cat include/config/kernel.release)" = "$release"
"${NM:-nm}" vmlinux | grep -cw __alta_filecache_changed > /dev/null
grep -qaF 'v5 automatic split + NPU export (freed space zeroed, cleared at start)' vmlinux
grep -qaF 'cpu_clk_settle_us' vmlinux
grep -qaF 'axi_sram' drivers/gpu/drm/etnaviv/etnaviv.ko
grep -qaF 'hw_job_prio' drivers/gpu/drm/etnaviv/etnaviv.ko

out=$here/out
rm -rf "$out"
mkdir -p "$out/mods"
make "${kmake[@]}" LOCALVERSION="$LV" INSTALL_MOD_PATH="$out/mods" INSTALL_MOD_STRIP=1 DEPMOD=/bin/true modules_install
rm -f "$out/mods/lib/modules/$release/build" "$out/mods/lib/modules/$release/source"
# the USB WiFi's driver: the running tree also has the out-of-tree rtw88 (~/rtw88, lwfinger) as rtw_*.ko beside the
# in-tree rtw88_*.ko, and /etc/modprobe.d/blacklist-rtw88.conf blacklists the in-tree rtw88_8821cu: build it here too
if [[ -n ${EXT_RTW88:-} ]]; then
	make -j"${JOBS:-3}" "${kmake[@]}" LOCALVERSION="$LV" M="$EXT_RTW88" modules
	d=$out/mods/lib/modules/$release/kernel/drivers/net/wireless/realtek/rtw88
	for k in "$EXT_RTW88"/rtw_*.ko; do "${STRIP:-strip}" --strip-debug -o "$d/$(basename "$k")" "$k"; done
	test -s "$d/rtw_8821cu.ko"
	modinfo_vermagic=$(strings "$d/rtw_8821cu.ko" | grep -m1 '^vermagic=')
	[[ $modinfo_vermagic == "vermagic=$release "* ]] || { echo "rtw_8821cu vermagic: $modinfo_vermagic" >&2; exit 1; }
fi
tar -C "$out/mods" -czf "$out/modules-$release.tar.gz" lib
rm -rf "$out/mods"
gzip -n -1 -c arch/arm64/boot/Image > "$out/alta-up1-$release.gz"
cp .config "$out/config-$release"
cp System.map "$out/System.map-$release"
echo "$release" > "$out/release"
(cd "$out" && sha256sum alta-up1-*.gz modules-*.tar.gz config-* System.map-* > SHA256SUMS && cat SHA256SUMS)
echo "built $release in $out"
