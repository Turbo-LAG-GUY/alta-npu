#!/usr/bin/env bash
# Build alta_cpu_pmu.ko against the configured Alta kernel tree (same config + gcc 13.3 as the running kernel).
# Output: alta_cpu_pmu.ko and a pinned copy alta_cpu_pmu-<sha8>.ko (the root step loads the pinned copy).
set -euo pipefail
cd "$(dirname "$0")"
K=${KERNEL_SRC:-$HOME/kernel-patch/lc-kernel-src}
dtc -q -I dts -O dtb -o alta_cpu_pmu.dtbo alta_cpu_pmu.dtso
xxd -i -n alta_cpu_pmu_dtbo alta_cpu_pmu.dtbo | sed 's/^unsigned char/static const unsigned char/; s/^unsigned int/static const unsigned int/' > alta_cpu_pmu_dtbo.h
make -s -C "$K" M="$PWD" modules
sha=$(sha256sum alta_cpu_pmu.ko | cut -c1-8)
cp alta_cpu_pmu.ko "alta_cpu_pmu-$sha.ko"
echo "built alta_cpu_pmu-$sha.ko ($(modinfo -F vermagic alta_cpu_pmu.ko))"
sha256sum "alta_cpu_pmu-$sha.ko"
