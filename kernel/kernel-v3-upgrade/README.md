# Full-upgrade kernel 6.12.73-alta-up1 (2026-12-26)

Jordan 2026-12-26: "let's run through this a-f" over ~/alta-npu/research/axi-sram-v3-findings.md section 7; this is
item b (the "one full-upgrade kernel"). Installed as a ONE-start trial by root step 321 (Jordan runs it).

## What it is
Today's image (v2 file cache + alta_sram v5.1, built the same way as that kernel, with the same GCC 13 on the PC;
its inputs are in ../kernel-v2 and ../kernel-v2-npuiso) plus:
| change | why | default behaviour |
|---|---|---|
| CONFIG_UCLAMP_TASK, UCLAMP_TASK_GROUP (5 buckets) | per-task / per-cgroup clock hints for the clock manager instead of whole-cluster minimums | unchanged until something sets a clamp (RT tasks already get the top clock without uclamp; uclamp's RT default keeps that) |
| etnaviv 0001-0007 in the tree | the exact source of today's f317fc8f module (checked file by file), so no out-of-tree etnaviv; the tree's stray Kbuild/Makefile.outoftree removed | same driver |
| clk-g12a-settle.patch: `g12a.cpu_clk_settle_us` | the CPU clock notifiers' 100 us busy-waits make one clock change cost 0.86 ms (A53) / 1.5 ms (A73), ~9% of a core per cluster (../../research/clock-manager/clkcost/README.md) | 100 = upstream; only an A/B test may lower it |
| out-of-tree rtw88 (~/rtw88) built for this release | the USB WiFi uses its rtw_8821cu; the in-tree rtw88_8821cu is blacklisted (/etc/modprobe.d/blacklist-rtw88.conf) | same WiFi driver |
| its own device tree, /boot/alta-up1.dtb (make-dtb.sh) | ESP tree + counting-only CPU counters (no root step 313) + estimated energy model (A53 110, A73 550 from hi3660) | energy-aware scheduling OFF at boot (`sysctl.kernel.sched_energy_aware=0` on its command line) |
| release name 6.12.73-alta-up1 | uclamp changes the scheduler's data layout: its modules must not mix with the running kernel's | own /lib/modules dir, own initramfs, own GRUB entry |

Not in it: PMU sampling. The G12B ORs each cluster's PMU interrupts into one SPI, and the upstream PMU driver can't
use shared interrupts (linux-arm-kernel 2021-10 "Enable PMU counters for Khadas VIM3"; 2022-02 "add pmu to amlogic
meson sm1"), so counting only. OPP trims (dropping the A73's 500 MHz step) are left for a later device-tree A/B.

## Files
- `build.sh`: the build (WORK=, KMAKE_ARGS=, EXT_RTW88=); `pc-build.sh`: runs it on the x86 PC in /dev/shm (PC root disk
  98% full), nice 19, copies `out/` back with sha256 checks.
- `clk-g12a-settle.patch`, `make-dtb.sh` (-> `out-dtb/alta-up1.dtb`; `device-tree-changes.diff` here = its `out-dtb/changes.diff`, the whole device-tree change),
  `47_alta_full_upgrade` (in ../../system/full-upgrade/): the GRUB entry, generated from the v2 entry (same
  command line + `sysctl.kernel.sched_energy_aware=0`, `devicetree /boot/alta-up1.dtb`) and the one-shot block.
- `check-up1.sh`: after the trial start, checks everything above (no root). On today's kernel: 12 pass / 9 fail (the
  9 are exactly what only the upgrade has).

## The trial start
`sudo bash ~/alta-npu/root-steps/321-full-upgrade-kernel-trial.sh` installs it beside the running kernel and sets
`alta_up_try=1` in /boot/efi/alta-trial.env. At the next start GRUB sets it to 0 before starting the upgrade, so a hang
or crash -> switch off and on -> the usual kernel (v2). Nothing re-arms it (`--arm` for another start; `--remove` takes
it all away). If 46's block had picked v2 for that start, the block gives alta_try back.

After it starts: `./check-up1.sh`; then (with Jordan's OK for each NPU step) the usual NPU ladder; then the A/Bs the
upgrade enables: clock manager with uclamp instead of cluster minimums, energy-aware scheduling on/off, settle wait
100 / 20 / 5 us with a stability soak.

## Status (2026-12-26 evening)
The one-start trial above is history. The trial start passed all 23 checks of `check-up1.sh`, and root step 323 made
alta-up1 the default start: `alta-up1-rearm.timer` sets `alta_up_try=1` again 3 minutes after each good start, and a
failed start falls back to v2. Root step 324 adds `g12a.cpu_clk_settle_us=20` to its command line after the soaks
(../../research/clock-manager/ab-up1/README.md); `check-up1.sh` expects the command line's value.

## This copy (alta-npu/kernel)
A copy of the build folder in the kernel workspace (`~/Documents/AI_Projects/alta-filecache/kernel-v3-upgrade`), laid
out so `build.sh` and `pc-build.sh` find their inputs at the same relative paths: `../kernel-v2` (file cache v2) and
`../kernel-v2-npuiso` (alta_sram v5.1), with the allocator source and the etnaviv patches from this repo
(`research/axi-sram-cpu/module`, `patches/`). Also here: `config-6.12.73-alta-up1` (the built kernel's .config) and
`SHA256SUMS` (the built image, modules, config and System.map). Not here: the build outputs (`out/`, ~60 MB) and the
build log. The kernel source is Libre Computer's 6.12.73 at `6b2d05eda916`, configured as the board's
(`KERNEL_SRC=`, default `~/kernel-patch/lc-kernel-src`).
