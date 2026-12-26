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
