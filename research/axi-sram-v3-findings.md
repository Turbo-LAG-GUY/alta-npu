# AXI SRAM v3 and short CPU wake-ups: findings for the full upgrade (2026-12-24 .. 12-25)

Everything below was measured on the Alta (A311D: 2x A53 cpu0-1, 4x A73 cpu2-5, VIPNano NPU, 1 MiB AXI SRAM) on
kernel 6.12.73-g6b2d05eda916 with alta_sram v5.1. Details, scripts and raw results are in the files under
[Sources](#sources).

## In one table

| Finding | Number | What it means for the upgrade |
|---|---|---|
| The CPU clock is the big lever for short wake-ups | A73 wake-up 2.05-2.07x faster at full clock (7.8 -> 3.8 ms), A53 1.06-1.84x | Manage the clock, not the cache |
| A predictive clock manager works from user space | Benchmark 1.96x on an A73, 1.65x on an A53; tray script npu_status.py 5.2 -> 3.0 ms; clock raised ~4-6% of the time | Keep it, run it as a service, add uclamp later |
| Code run from the SRAM barely helps | 1-5% faster, about the noise; cache-cold wake = warm wake | Drop "hot code in SRAM" for the desktop |
| Page tables in the SRAM: small ceiling on the desktop | Worst-case random-page chase 1.08x (A53 idle) to ~2x (A73, DRAM saturated) | Only for DRAM-saturated workloads; measure a game under FEX first |
| Real programs' wake-ups move far more data than the SRAM holds | 1-4 MB of DRAM traffic per wake-up vs a 512 KiB share | The SRAM can't hold a desktop program's working set |
| The SRAM is fast and flat under load | Cached miss 59 ns idle, 92-103 ns with 3 DRAM hogs (DDR: 133-159 ns idle, 398-884 ns loaded) | Good for small, hot, shared data when DRAM is busy (NPU tensors already) |
| The SRAM can run code | First instruction fetch from it works on A53 and A73 | Possible later, but see the security row |
| The NPU could reach all of the SRAM | Closed by alta_sram v5/v5.1 + the npuiso Teflon builds, no cost (8.05 vs 8.10 ms) | Set `axi_sram=N` before any code or page tables go in the SRAM |
| The kernel lacks uclamp, CPU counters and an energy model | `CONFIG_UCLAMP_TASK` off; no arm-pmu node in the device tree; no `dynamic-power-coefficient` | One "full upgrade" kernel can fix all three (it needs all modules rebuilt) |

## 1. The SRAM itself
- 1 MiB at physical 0xff000000. alta_sram (built into the kernel) gives the NPU a guaranteed 512 KiB floor and shares
  the rest with the CPU and the Mali through `/dev/alta-sram`. One allocation per open file; cached CPU mappings
  need `allow_cached=1` (a module parameter, root).
- CPU pointer-chase latency (cached mapping, root step 291):

  | core | SRAM idle | DDR idle | SRAM, 3 DRAM hogs | DDR, 3 DRAM hogs |
  |---|---|---|---|---|
  | A73 | 58.9 ns | 132.6-159.1 ns | 92.2 ns | 398-488 ns |
  | A53 | 58.9 ns | 137.2-140.6 ns | 102.7 ns | 825-884 ns |

  Write-combine stores reach 7-8 GB/s from one core: the SRAM behaves like a second, separate 1 MiB memory channel.
- The SRAM keeps its contents across a reboot (515,653 non-zero bytes found at the first v5 boot), so v5.1 clears it
  at start. Anything secret placed there must assume it survives a warm reboot unless cleared.
- The read cache (v2, live): about 4 hits a second (108k in 7.7 h, 77% sub-page). Its gain is capped well under a
  second per day: the SRAM is better spent elsewhere.
- The interconnect accepts instruction fetches from the SRAM: 512 functions run correctly from a cached, executable
  SRAM mapping on both core types (`axi-sram-pagetables/hotcode/canary.c`).

## 2. Security (must come first)
- Was: etnaviv's SRAM buffer always covered all 1 MiB, so any program that could open the NPU could have the NPU read
  or overwrite the CPU and GPU share.
- Now: alta_sram v5 exports exactly a program's own NPU reservation as a dma-buf, and Teflon imports that buffer;
  freed SRAM is zeroed; v5.1 clears it at boot. The kit, strips and upscaler libraries and Alta Chat's engines use
  these builds. Timing A/B: 8.05 ms vs 8.10 ms (no measurable cost); byte-identical outputs.
- **Still open:** etnaviv's legacy whole-SRAM path (`axi_sram=Y`) for old pinned builds. Turning it off at boot is the
  prerequisite for putting code, page tables or anything privileged in the SRAM.

## 3. Idea 1: page tables in the SRAM
- Extra cost of a page-table lookup that misses the caches (pointer chase over 384 MiB, a new random page each step):

  | core | load | extra cost from DRAM | share of each access | if the tables were in SRAM |
  |---|---|---|---|---|
  | A53 | idle | 78 ns | 31% | ~1.08x faster |
  | A73 | idle | 151 ns | 53% | ~1.47x |
  | A53 | 3 DRAM hogs | 688 ns | 53% | ~1.8x |
  | A73 | 3 DRAM hogs | ~1000 ns | 56% | ~2x |

- That is a worst case: real programs change pages far less often. A53/A73 have no page-walk or L2-TLB counter, and
  L2 refills include prefetches, so counters alone can't size the real gain.
- 512 KiB holds the last-level tables for 256 MiB of memory; the system has ~51 MB of page tables. Linux keeps
  per-page metadata (struct page) for every page table, which SRAM doesn't have: a lot of kernel work.
- 2 MiB huge pages are effectively unavailable after a few hours of uptime (fragmentation), so the cheaper fix for
  TLB pressure isn't available either.
- **Verdict:** small ceiling on the desktop. Worth measuring only for a DRAM-saturated workload: a game under FEX
  (Portal), with CPU counters on.

## 4. Idea 3: a manager that loads hot program pieces into the SRAM
- What repeats: ~4,000 wake-ups per second from ~160 threads: browser, gnome-shell (205/s at ~850 us), GPU job
  kworkers, Python loops (tray scripts), the cpufreq governor's own threads (27% of an A53 + 11% of an A73 at the time).
- Real programs (CPU counters, root step 313): per-wake DRAM traffic 1-4 MB (2-7x the 512 KiB share); all
  candidates together use ~40% of one core.
- The code is small and shared: in the four Python tray scripts, 50% of the CPU time is in 100 KiB of code, 80% in
  292 KiB, 90% in 468 KiB (73% python3.12 itself, 22% libc). One copy would serve every Python process.
- **Prototype** (`axi-sram-pagetables/hotcode/`): `sramtext.c` (LD_PRELOAD) copies the hot pages into one cached SRAM
  allocation and maps them over the original code at the same addresses; Python runs normally with 224 KiB of its
  hottest code in the SRAM. Timing (3 rounds, code left alone vs a RAM copy vs an SRAM copy):

  | condition | left alone | SRAM copy | change |
  |---|---|---|---|
  | A53 idle, cache-cold | 8.65 ms | 8.48 ms | -2% |
  | A53 DRAM busy, cache-cold | 9.63 ms | 9.42 ms | -2% |
  | A73 idle, cache-cold | 7.91 ms | 7.87 ms | -1% |
  | A73 DRAM busy, cache-cold | 3.83 ms | 3.78 ms | -1% |

  Cache-cold and warm wake-ups take the same time: fetching code isn't what slows a wake-up down.
- **Verdict:** code in the SRAM is a 1-5% effect. What's worth keeping from idea 3 is the manager's other half:
  learn when each program wakes and prepare just before. That works for the clock (section 5).
- Lessons for any SRAM code use: per-page MAP_FIXED over code works; one allocation per open file means sharing one
  copy across processes needs the dma-buf export + fd passing; the read cache gives its banks back on demand.

## 5. The CPU clock: the real lever
- schedutil lowers the clock in every idle gap (cpu4 fell to 1.2 GHz within a 20 ms gap), and a short wake-up
  mostly runs before it climbs again. A busy loop on a sibling core (holding the cluster at full clock) showed the
  size of it:

  | core | gap | clock left alone | clock kept up | speed-up |
  |---|---|---|---|---|
  | A73 | 20 ms | 7.79 ms | 3.81 ms | 2.05x |
  | A73 | 250 ms | 8.03 ms | 3.91 ms | 2.06x |
  | A73 | 1 s | 7.84 ms | 3.79 ms | 2.07x |
  | A53 | 20 ms | 8.32 ms | 7.88 ms | 1.06x |
  | A53 | 250 ms | 14.85 ms | 8.07 ms | 1.84x |
  | A53 | 1 s | 10.84 ms | 8.83 ms | 1.23x |

  This probably also explains the November result where busy loops tripled glmark2's frame rate.
- **Clock manager** (`clock-manager/clockmgr.c`, root step 318 makes the minimum-clock files writable): perf
  context-switch records per target thread (no root) mark each wake-up; regular beats (GLib timers) are predicted;
  the cluster's minimum clock goes to its maximum 2 ms before the predicted start (or at the wake-up if there is no
  prediction) and back at the end (cap 30 ms). Trial, 2026-12-25:

  | target | clock left alone | manager (predict) | speed-up | clock raised |
  |---|---|---|---|---|
  | benchmark, 250 ms tick, A73 | 8.33 ms | 4.26 ms (react only: 4.59) | 1.96x | 4.0% of the time |
  | benchmark, 250 ms tick, A53 | 14.42 ms | 8.74 ms (react only: 9.22) | 1.65x | 5.6% |
  | npu_status.py (1 s timer) | 5.7 / 4.7 ms | 3.0 / 2.9 ms | ~1.8x | |
  | sram_status.py (heavy, irregular) | 46.1 / 46.0 ms | 30.9 / 31.8 ms | ~1.47x | |
  | gpu_status.py (irregular, react only) | 9.8 / 10.2 ms | 8.0 / 7.7 ms | ~1.27x | |
  | fpga_status.py (2 s timer) | 5.8 / 10.8 ms | 7.9 / 7.6 ms | unclear (its baseline varied) | |

  Predictions hit 169 of 173 (A73) and 145 of 153 (A53) benchmark wake-ups, 55 of 55 for npu_status.py. Cost with the
  four tray scripts: the A73 cluster spent ~2.5 s more per minute at 2.2 GHz (4.8-4.9 s -> 7.3-7.5 s), the A53 cluster
  ~0.5 s more; the manager's ~300-400 clock writes a minute didn't change the system's clock-change count (the
  governor alone makes ~3,300 a minute on the A73s and ~7,000 on the A53s).
- Limits: the minimum clock is per cluster, so a raise speeds up everything on it; each clock change costs about
  1.1 ms of CPU (likely the PLL relock / regulator path: the governor's threads used 27% + 11% of a core on
  2026-12-24); there is no power sensor and no CPU energy model, so energy can only be estimated from time at each clock.
- schedutil `rate_limit_us`: keep 75 us. 20,000 cut the governor's overhead (3.9% + 3.5% of a core) but made a 5 ms
  burst after idle 1.4-1.7x slower; 2,000 changed nothing (changes come every ~10 ms anyway).

## 6. Platform gaps found
- **No uclamp** (`CONFIG_UCLAMP_TASK` off): no per-task "run me fast" hint; the clock manager has to raise whole
  clusters.
- **No CPU counters** (no arm-pmu node in the device tree): root step 313 adds counting-only perf until a reboot; no
  sampling on hardware events, and A53/A73 lack page-walk / L2-TLB events anyway.
- **No CPU energy model** (no `dynamic-power-coefficient`): the scheduler can't do energy-aware placement, and costs
  can't be priced.
- **Expensive clock changes** (~1.1 ms of CPU each) and a busy governor.
- **No large pages** after hours of uptime (fragmentation).
- **The SRAM survives reboots** (cleared by v5.1 at start).

## 7. Recommendations for the full upgrade (in order)
1. **Close the SRAM hole:** `axi_sram=N` at boot (old pinned Teflon builds then keep their tensors in RAM).
2. **One "full upgrade" kernel** (new release name, all modules rebuilt, including the patched etnaviv and the other
   out-of-tree modules; new initramfs and boot entry; the alta_try way back kept):
   - `CONFIG_UCLAMP_TASK=y` and `CONFIG_UCLAMP_TASK_GROUP=y`: per-task and per-cgroup clock hints.
   - An arm-pmu node with its interrupts in the device tree: permanent CPU counters with sampling (perf record on
     cycles, cache and TLB events) instead of root step 313's counting-only module.
   - `dynamic-power-coefficient` (and `capacity-dmips-mhz`) for the CPUs: an energy model, energy-aware scheduling,
     and a way to price clock decisions.
   - alta_sram v5.1 built in, as now.
3. **The clock manager as a service:** start it at login for the tray scripts and other short periodic tasks.
   Next targets: gnome-shell's frames (90-205 wake-ups/s, vsync-paced, so predictable) and the game loop under FEX.
   With uclamp, raise the task's `uclamp.min` instead of the cluster minimum, and keep the predictive pre-raise only
   where the ~1 ms clock change would otherwise land inside the wake-up.
4. **Cheaper clock changes:** find where the ~1.1 ms per change goes (clock driver PLL relock vs the PWM regulator
   with no settling-time property); fewer OPPs or a regulator ramp property could cut both the governor's overhead
   and the manager's cost.
5. **SRAM uses worth keeping:** NPU tensors (done), and small hot data shared under DRAM load. Not hot code or page
   tables for the desktop. Re-check idea 1 only if a DRAM-saturated workload (Portal under FEX) shows real TLB/walk
   pressure once counters are permanent.
6. **Measurements still missing:** Portal under FEX with counters on; real power (no sensor on the board: a USB
   power meter on the supply would do).

## Tools built (reusable)
- `axi-sram-pagetables/ptwalk_bench.c`: page-walk cost, idle and with DRAM hogs.
- `axi-sram-pagetables/wake_inventory.py`: wake-ups per second per thread from /proc.
- `axi-sram-pagetables/measure_programs.py`: per-process counters (needs the CPU counters).
- `axi-sram-pagetables/hotcode/`: `canary.c` (code-from-SRAM test), `sramtext.c` (LD_PRELOAD hot-code loader, SRAM or
  RAM copy), `hotpages.py` (hot pages from a perf profile), `wakebench.py` (tray-script-like wake-up timer, steady-tick
  option), `dramhog.c`, `run.sh`.
- `clock-manager/clockmgr.c` (observe / react / predict, per-target wake-up statistics, restores the clocks on exit),
  `trial.sh`; root step 318 (minimum-clock files writable by jordan until reboot, `--revert`).
- `research/cpu-pmu/` + root step 313: counting-only CPU counters until a reboot.

## Sources
- `research/axi-sram-pagetables/README.md`: ideas 1 and 3, real-program counts, the hot-code prototype, the clock and
  uclamp sections; results in `results/` and `hotcode/results-20261225-221241/`.
- `research/clock-manager/README.md` and `trial-20261225-230320/`: the clock manager and its trial.
- `research/npu-sram-isolation/DESIGN.md`: the security fix (v5, v5.1, ladders, timing A/B).
- `research/axi-sram-cpu/README.md`: SRAM latency and bandwidth from the CPU (root steps 290-295).
- `research/cpufreq-ratelimit/README.md`: schedutil rate-limit measurements.
- `research/cpu-pmu/`: the counting-only CPU counter module.

## Run-through of section 7 (Jordan 2026-12-26: "let's run through this a-f")
- **a. Close the SRAM hole:** root step 319 (`319-npu-legacy-sram-path-off.sh`, `--check` OK, NOT run: Jordan runs
  it): etnaviv `axi_sram=N` now and at boot. All live NPU users already take their own share (npuiso builds); old
  pinned builds then keep tensors in RAM. The tray apps (live copies in ~/Documents/AI_Projects/npu-status) now show
  switch-off with alta_sram v5 as the safe state, not a warning (tests 54/54; `*.pre-axi-off` backups); they pick
  it up at the next login.
- **b. Full-upgrade kernel:** 6.12.73-alta-up1 built on the PC in /dev/shm (7 min) and reviewed: uclamp; etnaviv
  0001-0007 in the tree (the f317fc8f source, file for file); `g12a.cpu_clk_settle_us` (default 100); the out-of-tree
  rtw88 WiFi driver rebuilt (the USB WiFi's rtw_8821cu; the in-tree one is blacklisted); the same 3,816 modules as the
  running kernel; config differs only in uclamp and the release name. Own device tree: counting-only CPU counters
  and an estimated energy model (EAS off at boot). PMU sampling is impossible on the G12B (per-cluster ORed PMU
  interrupts). Root step 321 installs it beside the running kernel and arms ONE trial start (GRUB clears the flag
  first, so a hang falls back to the usual kernel). Not run: Jordan runs it, then reboots when he wants.
  `~/Documents/AI_Projects/alta-filecache/kernel-v3-upgrade/README.md`; `check-up1.sh` after the start.
- **c. Clock manager as a service:** user unit `alta-clockmgr` enabled and running (predict mode, the four tray
  scripts, rescans every 30 s, status in $XDG_RUNTIME_DIR/clockmgr.status; a minimum left raised by a killed run is put
  back at start and by ExecStopPost). First 24 min: predictions hit 96% (npu_status 1,399 of 1,409; its wake-ups 3.5 ms,
  5.2 ms without), the A73 cluster raised 5.6% of the time. sram_status.py ran 47.5 ms per wake (its wake-ups outlast
  the 30 ms cap). Root step 320 (NOT run) makes the minimum-clock permission permanent (318 lasts until reboot);
  without it the unit is skipped after a reboot.
- **d. Clock-change cost:** measured 0.86 ms (A53) / 1.51 ms (A73) per change, at 104 / 58 changes a second since boot
  = ~9% of one core per cluster. Cause: `udelay(100)` waits in four meson clock notifiers (sys_pll, cpub_clk,
  cpub_clk_dyn, postmux) that run several times per change, plus the PLL lock. The DT's `clock-latency` (50 us) is
  20-30x too low, which is why rate_limit_us is 75. Fixes: the tunable wait in the upgrade kernel (A/B with a soak),
  dropping the A73's 500 MHz step (same voltage as 1000, 19% of A73 changes). `clock-manager/clkcost/README.md`.
- **e. SRAM uses (decision recorded):** keep NPU tensors (per-program shares), the v2 file cache (Jordan's choice) and
  Alta Chat's read-out buffers; no hot code or page tables for the desktop (1-5% and ~1.08x measured). The loader
  (`sramtext.c`) stays as a research tool. `allow_cached` is Y until reboot (Jordan set it for the prototype).
- **Jordan ran 319, 320 and 321 on 2026-12-26 02:25.** Power measurement (part of f) is on hold: no meter yet
  ("we're gonna have to come back to that later").
- **f. Missing measurements:** `axi-sram-pagetables/portal-measure.sh [secs] [pattern]` (needs counters: the upgrade
  kernel or root step 313; Portal in a level; CPU only, Steam may be open) gives the idea-1 / idea-3 bounds plus clock
  time. Power: no sensor on the board; an inline USB-C power meter on the supply would give watts for the A/Bs (clock
  manager on/off, EAS on/off, settle wait 100 vs 20 us).
- **2026-12-26 afternoon: alta-up1 started well (check-up1.sh 23/23) and is now the DEFAULT start** (root step 323: re-arm timer
  3 min after each good start; a failed start falls back to v2). Comparisons on it (root step 322 knobs, this boot only;
  `research/clock-manager/ab-up1/README.md`):
  - uclamp.min 1024 on the task: wake test 7.9 -> 4.6 ms median, p90 10.3 -> 5.2 ms with no manager; with the clock manager too
    3.9 / 4.6 ms (manager alone 4.0 / 8.2 ms). The manager now has `--uclamp-min N`: it cuts the wake test's tail (p90 under
    5 ms in 4 of 4 runs vs 1 of 4 without it), but the four tray apps are within 1% either way. Jordan had the service run with it anyway (`--uclamp-min 1024`, 18:55).
  - Energy-aware scheduling ON: energy-model estimate 141 -> 110 mW on the desktop, but light work moves to the A53s and short
    wake-ups get up to 3x slower (wake test 7.6 -> 23.3 ms, npu_status 4.3 -> 12.5 ms). Keep it OFF.
  - Clock settle wait: 100 -> 20 us cuts a change from 1.54 to 1.07 ms (A73) and 0.82 to 0.40 ms (A53); 5 us adds little
    (1.00 / 0.32). 10-minute soaks at 20 and 5 us both PASS (~68 k changes each, 0 wrong results, 0 kernel errors, FPGA hang
    watcher quiet). One-hour soak at 20 us also PASS (290,565 + 201,002 changes, 30,612 loaded upward changes, 10.86 M checks,
    0 wrong, 0 kernel errors, FPGA recorder quiet over ~4,700 records). 20 us is the DEFAULT since root step 324 (Jordan ran it 17:51):
    on the alta-up1 command line, and set live.
  - The A73's 500 MHz step is already skipped on alta-up1 (energy model marks it inefficient): item d's "drop the 500 MHz step"
    is done by the energy model.
  - Power (watts) still unmeasured: the energy-model figures are estimates.
