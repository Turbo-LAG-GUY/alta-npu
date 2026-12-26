# Kernel builds

The board's own kernels, built from Libre Computer's 6.12.73 source (`6b2d05eda916`) with the patches below. These are
copies of the kernel workspace on the board (`~/Documents/AI_Projects/alta-filecache`); the images themselves are not
in the repo, and the root steps that installed them record their checksums.

| Folder | What it is |
|---|---|
| [kernel-v3-upgrade](kernel-v3-upgrade) | **6.12.73-alta-up1**, the default start since 2026-12-26: the build script (`build.sh`, `pc-build.sh` for the x86 PC), the clock settle patch ([clk-g12a-settle.patch](kernel-v3-upgrade/clk-g12a-settle.patch), `g12a.cpu_clk_settle_us`), the device-tree script and its diff (CPU counters, energy model), the after-boot check, the built kernel's config and checksums |
| [kernel-v2](kernel-v2) | Inputs from the AXI SRAM file cache v2 kernel (2026-12-07): `mm.patch` (page-cache hooks), `alta_filecache.h`, `buffered-read.inc` (the SRAM read cache) and `allocator.patch` (its hooks in the allocator) |
| [kernel-v2-npuiso](kernel-v2-npuiso) | `npu-export.patch`: alta_sram v5 / v5.1, each NPU program limited to its own share of the SRAM, freed space zeroed, SRAM cleared at boot ([research/npu-sram-isolation](../research/npu-sram-isolation)) |

alta-up1 applies, in order: `kernel-v2/mm.patch` and the file cache onto the allocator from
[research/axi-sram-cpu/module](../research/axi-sram-cpu/module) (`allocator.patch`, then `npu-export.patch`), the
etnaviv patches 0001-0007 from [patches/](../patches), and `clk-g12a-settle.patch`; then it turns on uclamp
(`CONFIG_UCLAMP_TASK`, `CONFIG_UCLAMP_TASK_GROUP`) and names the release `6.12.73-alta-up1`. Details and how to build:
[kernel-v3-upgrade/README.md](kernel-v3-upgrade/README.md). Installed by root steps
[321](../root-steps/321-full-upgrade-kernel-trial.sh) and [323](../root-steps/323-up1-default-kernel.sh); the settle
wait is 20 us at boot since [324](../root-steps/324-up1-settle-20-at-boot.sh).
