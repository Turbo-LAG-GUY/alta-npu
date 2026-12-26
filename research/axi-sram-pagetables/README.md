# AXI SRAM "v3": page tables (idea 1) and a hot program-piece manager (idea 3)

Started 2026-12-24. Jordan asked for ideas to take the AXI SRAM file cache to v3. v2's live counters (7.7 h: 108k hits,
~4/s, 77% sub-page) cap any file-cache gain at well under a second per day, so the ideas moved to other SRAM users:
1. page tables in the SRAM (this folder's measurements), 3. "an intelligent program context system that loads programs
in and out automatically, not full apps but smaller parts of programs like the repeating scripts" (Jordan).
(Idea 2 was a leaner file cache; idea 3 above is the scratch-memory idea extended.)

## Idea 1: how much do page walks cost here? (`ptwalk_bench.c`, CPU only, no root)
2 MiB huge pages were not usable for the comparison: memory is too fragmented after hours of uptime (`/proc/buddyinfo`
had no free order >= 8 blocks, compaction 3746 failures vs 11 successes, MADV_COLLAPSE = ENOMEM). So three pointer chases
through one 384 MiB region of 4 KiB pages (faulted in random order, so neighbouring pages are physically unrelated):
X new random page each access, N neighbour-page pairs (2nd walk finds its PTE line cached), S same-page pairs.
C = 2(x - n) = cost of a walk whose page-table line is cold (the part SRAM page tables would shorten).

`results/run2-384mib-random-phys.txt` (7 interleaved rounds, medians, 0 major faults; run1 is the biased first try):

| core | load | x ns/access | cold walk C | C share | SRAM read instead (root step 291) | x if C came from SRAM |
|---|---|---|---|---|---|---|
| A53 cpu0 | idle | 253 | 78 ns | 31% | 59 ns | ~234 (1.08x) |
| A73 cpu4 | idle | 287 | 151 ns | 53% | 59 ns | ~195 (1.47x) |
| A53 cpu0 | 3 DRAM hogs | 1298 | 688 ns | 53% | 103 ns | ~713 (1.8x) |
| A73 cpu4 | 3 DRAM hogs | 1767 | ~1000 ns (noisy, 1154-2625) | 56% | 92 ns | ~860 (~2x) |

Reading: a cold walk costs about one extra DRAM read. That's the WORST case (every access a new page in a big region),
not a real program. Limits:
- 512 KiB of SRAM holds 128 last-level tables = 256 MiB of address space; the system has 51 MB of page tables in all.
- Real programs' walk rates are unknown: **the board has no CPU PMU** (no arm-pmu node in its device tree, only the DDR
  PMU ff638080.pmu), so perf can't count TLB refills. Without that number there is no ceiling for real programs.
- Linux page tables need struct pages; the SRAM has none (ZONE_DEVICE/hotplug granularity is 2 MiB+, SRAM is 1 MiB).
- **Security: the NPU can write all 1 MiB.** etnaviv patch 0005 only makes SRAM buffers of exactly 1 MiB, so any
  process that can open the NPU render node can have the NPU overwrite the CPU/GPU share. Harmless for the file cache
  (CRC), but page tables or code there = privilege escalation. Prerequisite for ideas 1 and 3: etnaviv maps only
  the range the alta_sram allocator granted to that process.

## Idea 3: what repeats on this board? (`wake_inventory.py`, read-only /proc)
`results/wake-inventory-*.txt` (30 s, desktop + browser + this session): ~4000 wake-ups/s from 160 threads. Biggest:
browser (zen-bin threads 100-275/s), gnome-shell 205/s at ~850 us each, panfrost job kworkers 100-180/s at ~40-50 us,
fpgarec.py daemon 232/s (158 us each, 3.7% of a core: polling), and the **cpufreq governor kthreads: sugov:0 27% of
an A53 core, sugov:2 11% of an A73** (~1 ms per frequency change, ~180 changes/s; 4.2 M + 1.7 M since boot).
Many wakes are short (40-200 us): if each starts cache-cold, refilling a 256 KiB working set from DRAM (~4096 lines)
could cost as much as the wake itself. That is the case where SRAM helps; it is not measured yet (needs the PMU).

Design sketch (nothing built):
- Pieces = 4 KiB pages of code (later read-mostly data), grouped by file: shared libraries (libpython, libglib,
  libmozjs, ...) are shared across processes, so one SRAM copy serves every process that maps them.
- Profiler (no root): perf `cpu-clock` sampling (a software event, works without the PMU) for hot code pages; wake
  rates from /proc.
- Kernel side: a module VMA (VM_MIXEDMAP) mapped over a hot text range: its fault handler inserts the SRAM copy when
  loaded, else the normal page-cache page; eviction = zap the PTEs, the next fetch faults back to DRAM. No mm-core
  change; per-process opt-in first (LD_PRELOAD shim). Needs cached + exec mappings and I-cache maintenance on load.
- Policy daemon: score = wake rate x cold cost x sharers; learn periods, load before the expected wake, evict cold
  pieces, yield to NPU reservations at once (the existing allocator already does that).

## Next steps (in order)
1. CPU PMU without touching the device tree: a small module that registers an "armv8-pmu" platform device with no
   IRQs -> counting-only perf on all cores (check arm_pmuv3.c's probe table in the 6.12 source first). Root step.
   Gives TLB-refill / L2-refill counts for real programs: the ceiling for ideas 1 and 3 (and perf for everything else).
2. etnaviv: NPU SRAM buffer limited to the caller's alta_sram grant (prerequisite for 1 and 3; NPU ladder needed).
3. Only if step 1 shows real programs spending several % in cold walks / cold wake-ups: build idea 3 (user-space
   pieces first), then idea 1 (kernel, much bigger).
Side wins found on the way: governor overhead (schedutil rate limit, root, Jordan's call), fpgarec polling.

## Real programs (2026-12-24 17:54, PMU from root step 313; `measure_programs.py`, `results/programs-*`)
20 s, user-space counts per process (browser closed by then):

| process | cpu% of a core | wake/s | IPC | L1 TLB refills / 1000 instr | L2 refills per wake | per wake |
|---|---|---|---|---|---|---|
| gnome-shell | 29.5 | 90 | 0.89 | 1.4 | 35,376 | 2.3 MB |
| sram_status.py | 5.3 | 4 | 0.62 | 27.9 | 23,502 | 1.5 MB |
| gpu_status.py | 1.6 | 3 | 0.59 | 27.4 | 19,049 | 1.2 MB |
| npu_status.py | 1.1 | 2 | 0.53 | 33.3 | 15,378 | 1.0 MB |
| fpga_status.py | 1.2 | 1 | 0.40 | 11.1 | 59,208 | 3.8 MB |
| fpgarec.py | 0.8 | 17 | 0.64 | 7.3 | 1,644 | 105 KB |
| ding (gjs) | 0.9 | 6 | 0.60 | 15.0 | 8,252 | 0.5 MB |

- A53/A73 have no walk or L2-TLB event, and L2 refills overlap (and include prefetches), so "every refill costs a
  full DRAM read" bounds come out above 100%: counters alone can't size the gain.
- What decides it: each program's per-wake DRAM traffic is 2-7x the whole 512 KiB CPU/GPU share, and all of them
  together use ~40% of one core. Even halving their memory stalls saves a few % of one core. The one that fits
  (fpgarec, 105 KB/wake) uses 0.8% of a core; fixing its polling is the better win.
- Verdict for the desktop: ideas 1 and 3 have small ceilings. Not yet measured: a game under FEX (Portal), the one
  big repeating CPU workload left; measure it the next time Jordan plays (perf stat -p on the "exe" process).

## Idea 3: how much code do the repeating scripts really run? (2026-12-25, perf cpu-clock, no root, no PMU)
Back to the original idea after the security fix. 30 s of `perf record -e cpu-clock:u -F 4000` on the four Python tray
scripts (sram/gpu/npu/fpga_status.py, ~9% of one core together), 5,566 samples, every one in file-backed code
(`results/hotcode-20261225-*`: samples + each process's maps):

- 73% in `/usr/bin/python3.12` (Ubuntu's python3 has the interpreter built in, no libpython), 22% in libc, 3% glib,
  the rest under 1% each (gobject, gio, gtk, _gi). The same pages serve every process: one SRAM copy would cover all
  four, and every other Python script on the board.
- **50% of the samples fall in 25 pages (100 KiB), 80% in 292 KiB, 90% in 468 KiB**, 99% in 1.1 MiB; 1.4 MiB touched.
  So the hot code fits in the 512 KiB CPU/GPU share; the per-wake traffic measured earlier (1-4 MB) is mostly data.
- Still unknown: how much of each wake is instruction-fetch misses to DRAM (needs the PMU again: root step 313 is
  live only until a reboot, and the board rebooted into v5.1). That is the ceiling for code-in-SRAM.

Next, to try idea 3 directly (needs Jordan): a user-space prototype. An LD_PRELOAD shim reads the hot-page list,
copies those pages into a cached `/dev/alta-sram` allocation, cleans the D-cache / invalidates the I-cache, and maps
each SRAM page over its code page at the same address (MAP_FIXED, read + exec). A benchmark times the scripts'
refresh with the code in DRAM vs SRAM, idle and with 3 DRAM hogs. Needs `allow_cached=1` (sudo, until reboot) and is
the first instruction fetch from the SRAM ever on this board: if the interconnect refuses fetches the process gets
SIGBUS (small chance of a whole-board error). Code in the SRAM also needs `axi_sram=N` before it is used for real.

## Idea 3 prototype: hot code run from the SRAM (2026-12-25, Jordan's OK; `hotcode/`, results in `hotcode/results-20261225-221241`)
Jordan set `allow_cached=1` (until reboot). CPU only, no NPU, no kernel messages in any run.

- **First instruction fetch from the AXI SRAM on this board** (`hotcode/canary.c`): 512 tiny functions written to a cached
  SRAM page, pushed out with DC CIVAC, read back from the SRAM, mapped read + exec and called: right on an A53 (cpu0)
  and an A73 (cpu4). The interconnect accepts instruction fetches from the SRAM.
- **Loader** (`hotcode/sramtext.c`, LD_PRELOAD): copies the listed hot code pages into one cached `/dev/alta-sram`
  allocation (or a memfd in RAM, the control with the same mapping shape), checks the copies in the store itself,
  then maps each run of pages over the original code at the same address. Python ran normally from it: 56 of the 59
  listed pages (224 KiB, 35 runs) from the SRAM; the other 3 belong to `_json`, loaded after start-up. The file cache
  handed its SRAM banks back for the allocation and refilled afterwards, as designed.
- **Benchmark** (`hotcode/wakebench.py`): a tray-script-like refresh (about 40 /proc and /sys files parsed, a JSON round
  trip, formatted lines) every 20 ms; "cold" = 8 MiB streamed through the caches before each wake. Hot pages from a perf
  profile of the benchmark itself (`hotpages.py`): 236 KiB covers 73% of its samples. `run.sh`: 3 rounds with the mode
  order rotated, 200 wakes per run, median of the per-run medians:

| condition | code left alone | copy in RAM | copy in SRAM | SRAM vs left alone | SRAM vs RAM copy |
|---|---|---|---|---|---|
| A53, idle, cold | 8,647 us | 8,984 | 8,479 | 0.980 | 0.944 |
| A53, 3 DRAM hogs, cold | 9,628 | 9,906 | 9,419 | 0.978 | 0.951 |
| A73, idle, cold | 7,914 | 7,936 | 7,870 | 0.994 | 0.992 |
| A73, 3 DRAM hogs, cold | 3,829 | 3,819 | 3,779 | 0.987 | 0.989 |
| A53, idle, warm | 8,755 | 8,838 | 8,450 | 0.965 | 0.956 |
| A73, idle, warm | 7,783 | 7,835 | 7,935 | 1.020 | 1.013 |

- **Code in the SRAM saves 1-5%**, about the size of the round-to-round spread (A53 per-round medians overlap; the A73
  hog case is consistently ~1.3% faster). Cold and warm wakes take the same time: this wake is not held up by fetching
  its code from DRAM, so moving code to the SRAM can't do much for it.
- **The clock is the big lever.** With the hogs, the A73 wake took 3.8 ms instead of 7.9: the hogs keep the A73 cluster
  (one frequency for cpu2-5) at full speed. Checked with a plain busy loop on cpu5 (`clock-check.txt`): cpu4 at
  2,208,000 kHz, 3.81 ms per wake; without it the governor had dropped cpu4 to 1,200,000 kHz between wakes, 7.80 ms. A
  20 ms sleep is enough for schedutil to lower the clock, and each short wake runs mostly before it climbs again. This
  is probably also what the unexplained "busy loops raise glmark2 FPS" result (2026-11) was.
- Verdict: for short periodic wakes, code in the SRAM is a 1-5% effect and the CPU clock a 2x effect. Idea 3's
  "learn when it wakes, prepare just before" fits the clock better than the cache: raise the clock (or the task's
  utilisation clamp, `sched_setattr` uclamp.min) just before a predicted wake instead of loading code. Idea 1 (page
  tables) targets the same kind of short accesses and the same small DRAM share, so a bigger win is unlikely there too,
  apart from DRAM-saturated workloads (a game under FEX, still unmeasured).

## Clock manager with uclamp: not possible on this kernel yet (2026-12-25, Jordan: "try the clock manager with uclamp")
- **`CONFIG_UCLAMP_TASK is not set`** in the running kernel (/proc/config.gz; no sched_util_clamp sysctls). Turning it on
  adds fields to every task's and run queue's scheduler data, which every module is built against: it needs a new
  kernel release with all modules rebuilt (the patched etnaviv and the other out-of-tree modules too), a new initramfs
  and boot entry. The v5/v5.1 images could keep "same release, same modules" only because they changed no such config.
- No power data to price a boost: no `dynamic-power-coefficient` in the device tree (no energy model for the CPUs), no
  power-supply or power hwmon sensor. Clock steps: A53 (cpu0-1) 0.5-2.016 GHz, A73 (cpu2-5, one policy) 0.5-2.208 GHz.
- What a raised clock gives at the tray scripts' gaps (`hotcode/results-20261225-221241/clock-gaps.jsonl`; wakebench warm, a busy loop on a
  sibling core standing in for a raised minimum clock):

| core | gap | clock left alone | clock kept up | speed-up |
|---|---|---|---|---|
| A73 cpu4 | 20 ms | 7.79 ms | 3.81 ms | 2.05x |
| A73 cpu4 | 250 ms | 8.03 ms | 3.91 ms | 2.06x |
| A73 cpu4 | 1 s | 7.84 ms | 3.79 ms | 2.07x |
| A53 cpu0 | 20 ms | 8.32 ms | 7.88 ms | 1.06x |
| A53 cpu0 | 250 ms | 14.85 ms | 8.07 ms | 1.84x |
| A53 cpu0 | 1 s | 10.84 ms | 8.83 ms | 1.23x |

- Routes: (1) delegate the per-cluster minimum clock (`cpufreq/policy0,2/scaling_min_freq`, root step) so a user-space
  manager can raise it just before a predicted wake and drop it after: works on this kernel, can boost *before* the wake
  (uclamp only acts once the task runs), thermal limits still win (cpufreq QoS), but it lifts the whole cluster and each
  clock change costs ~1.1 ms of CPU (2026-12-24). (2) A uclamp kernel (above): per task, standard, a big job.
- No user-space-only way found: a short busy loop can't raise schedutil's estimate fast enough (PELT ramps over ~32 ms).

