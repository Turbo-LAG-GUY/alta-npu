#!/usr/bin/env bash
# check-up1.sh: after the trial start of 6.12.73-alta-up1 (root step 321), check what it should bring. No root, no NPU.
set -u
ok=0; bad=0
pass() { echo "PASS $*"; ok=$((ok + 1)); }
fail() { echo "FAIL $*"; bad=$((bad + 1)); }
t() { local what=$1; shift; if "$@" > /dev/null 2>&1; then pass "$what"; else fail "$what"; fi; }
t "running 6.12.73-alta-up1" test "$(uname -r)" = 6.12.73-alta-up1
t "uclamp: sched_util_clamp_min sysctl" test -e /proc/sys/kernel/sched_util_clamp_min
t "uclamp: cgroup cpu.uclamp.min" sh -c 'ls /sys/fs/cgroup/user.slice/cpu.uclamp.min'
t "energy-aware scheduling off at boot" test "$(cat /proc/sys/kernel/sched_energy_aware 2>/dev/null)" = 0
t "CPU counters without step 313" sh -c 'ls /sys/bus/event_source/devices | grep -q armv8_pmuv3'
P=$(command -v perf || echo /usr/lib/linux-tools-6.8.0-149/perf)
t "perf stat counts instructions" sh -c "$P stat -x, -e instructions:u true 2>&1 | grep -q '^[0-9]'"
t "energy coefficients in the tree" test -e /proc/device-tree/cpus/cpu@100/dynamic-power-coefficient
# settle wait: 100 us stock, or what the command line asks for (root step 324 sets 20 on the alta-up1 entry)
SW=$(tr ' ' '\n' < /proc/cmdline | sed -n 's/^g12a\.cpu_clk_settle_us=//p' | tail -1); SW=${SW:-100}
t "clock settle knob = $SW (command line or stock)" test "$(cat /sys/module/g12a/parameters/cpu_clk_settle_us 2>/dev/null)" = "$SW"
t "etnaviv is the in-tree patched build" sh -c 'modinfo -n etnaviv | grep -q kernel/drivers/gpu/drm/etnaviv/etnaviv.ko'
for p in keep_powered axi_sram hw_job_limit hw_job_prio; do t "etnaviv parameter $p" test -e /sys/module/etnaviv/parameters/$p; done
t "etnaviv keep_powered = Y" test "$(cat /sys/module/etnaviv/parameters/keep_powered 2>/dev/null)" = Y
t "alta_sram v5+ (npu_exports)" test -e /sys/module/alta_sram/parameters/npu_exports
t "file cache v2 on" test "$(cat /sys/module/alta_sram/parameters/filecache_version 2>/dev/null)" = 2
t "/dev/alta-sram" test -c /dev/alta-sram
t "NPU render node present" sh -c 'ls /sys/class/drm/ | grep -q renderD'
t "desktop up (graphical.target)" systemctl is-active --quiet graphical.target
t "network default route" sh -c 'ip route | grep -q ^default'
t "USB WiFi driver rtw_8821cu (out-of-tree rtw88) loaded" sh -c 'lsmod | grep -q "^rtw_8821cu "'
t "WiFi link up" sh -c 'ip -br link | grep -q "^wlx.* UP"'
t "clock manager running" systemctl --user is-active --quiet alta-clockmgr
echo "kernel warnings since boot (readable as jordan):"
journalctl -k -b -p warning --no-pager 2>/dev/null | tail -15 || dmesg -l warn,err 2>/dev/null | tail -15
echo "$ok passed, $bad failed"
