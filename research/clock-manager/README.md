# Clock manager: raise the CPU clock just before a predicted short wake-up (2026-12-25)

Jordan 2026-12-25: "yes write the min clock root step and build the manager", after the AXI SRAM idea-3 prototype
showed that code in the SRAM saves 1-5% on a short periodic wake-up while the CPU clock halves it
(`../axi-sram-pagetables/README.md`, "Idea 3 prototype" and "Clock manager with uclamp").

## Why not uclamp
The running kernel has `CONFIG_UCLAMP_TASK` off. Turning it on changes the scheduler's per-task data that every module
is built against, so it means a new kernel release with all modules rebuilt. The lever that is left: each cluster's
minimum clock, `cpufreq/policy0/scaling_min_freq` (A53s, cpu0-1) and `policy2/scaling_min_freq` (A73s, cpu2-5).
Root step [318](../../root-steps/318-cpu-min-clock-for-jordan.sh) makes those two files writable by jordan until the
next reboot (`--revert` undoes it). Thermal limits still win over a raised minimum.

## clockmgr.c
- **Sees wake-ups without root:** one perf context-switch stream per target thread (software dummy event, user level;
  `perf_event_paranoid` 2 allows it for one's own processes): switch-in / switch-out with CLOCK_MONOTONIC times and the
  CPU. An episode (one wake-up) starts at a switch-in after a quiet gap and ends after `--quiet-us` (3 ms) asleep.
- **Predicts:** when the gaps between the last episode starts agree within 2% (at least 2 ms), the next start is
  predicted and the cluster the thread last ran on gets its minimum raised to its maximum clock `--lead-us` (2 ms)
  before it. Without a prediction (or when it misses) the clock is raised when the thread wakes (react).
- **Lets go:** at the episode's end, after `--cap-ms` (30 ms) at most, or `--tol-us` (3 ms) after a predicted start
  that didn't come. Targets whose median episode runs longer than `--long-ms` (50 ms) are left alone. On exit both
  minimums go back to their values at start.
- **Measures:** per target, episodes, median CPU time and wall time per episode, the period, prediction hits and
  misses, raises, and per cluster the clock writes and the total time raised. `--mode observe` never writes (the
  baseline, and needs no root step).

Build: `gcc -O2 -Wall -o clockmgr clockmgr.c`.
Run: `./clockmgr --mode predict -n npu-status/sram_status.py -n npu-status/npu_status.py --duration 60`.

## First looks (observe mode, no clock changes)
- The tray scripts, 20 s: sram_status.py 27 episodes, 45.4 ms median, 1.0 s period; gpu_status.py 14, 10.9 ms,
  irregular; npu_status.py 20, 5.8 ms, 1.0 s; fpga_status.py 10, 18.2 ms, 2.0 s. GLib timers keep a steady beat, so
  three of the four are predictable.
- Checked against wakebench's own timer: the manager measured an 8.19 ms median wake-up where wakebench measured
  8.26 ms. With `--period-ms 250` (a steady tick, as GLib timers do) the manager finds the 250 ms period.

## Trial (`trial.sh`, needs root step 318)
wakebench on a 250 ms tick on cpu4 and cpu0, observe / react / predict, 3 rounds; then the four tray scripts in
observe / predict / observe / predict for 60 s each, with each cluster's time at each clock and clock-change count.
Ran 2026-12-25 23:03-23:14 after Jordan ran root step 318 (`trial-20261225-230320/`, log beside it). No problems; both
minimums back at 500000 afterwards.

| target | clock left alone | react | predict | speed-up (predict) | clock raised |
|---|---|---|---|---|---|
| wakebench, 250 ms tick, cpu4 (A73) | 8.33 ms | 4.59 ms | 4.26 ms | 1.96x | 4.0% of the time |
| wakebench, 250 ms tick, cpu0 (A53) | 14.42 ms | 9.22 ms | 8.74 ms | 1.65x | 5.6% |

Medians of 3 rounds (A73 per round: observe 8.28 / 8.34 / 8.33, predict 4.13 / 4.26 / 4.26). Predictions hit 169 of 173
(A73) and 145 of 153 (A53). Each run: ~130 clock writes in 17 s.

Tray scripts (60 s windows, observe / predict / observe / predict; median CPU time per wake-up from the manager):

| script | observe | predict | change |
|---|---|---|---|
| npu_status.py (1 s timer, 55/55 predicted) | 5.7 / 4.7 ms | 3.0 / 2.9 ms | ~1.8x |
| sram_status.py (heavy, extra irregular wake-ups) | 46.1 / 46.0 ms | 30.9 / 31.8 ms | ~1.47x |
| gpu_status.py (irregular: react only) | 9.8 / 10.2 ms | 8.0 / 7.7 ms | ~1.27x |
| fpga_status.py (2 s timer, 25/25 predicted) | 5.8 / 10.8 ms | 7.9 / 7.6 ms | unclear: its baseline varied |

Cost (cpufreq stats): the A73 cluster spent 4.8 / 4.9 s per minute at 2.2 GHz without the manager and 7.5 / 7.3 s
with it (+2.5 s, ~4% of the time); the A53 cluster 3.9 / 3.3 s vs 4.0 / 4.3 s. The manager wrote 300-400 clock changes
a minute, lost in the governor's own (A73 ~3,300 / min, A53 ~7,000 / min, unchanged). No power sensor, so no energy
figure. Findings for the full upgrade: `../axi-sram-v3-findings.md`.

## As a service (2026-12-26, Jordan: "let's run through this a-f", item c)
- clockmgr.c: `--rescan-s` finds restarted targets, exited threads are dropped (perf EPOLLHUP), `--status FILE` every
  `--status-s`, a minimum found at the maximum at start is taken as left over by a killed run and put back at once.
  Tested: a target that exits and restarts is followed (same slot), a leftover 2208000 minimum goes back to 500000.
- `~/alta-npu/system/clockmgr/alta-clockmgr.service` -> ~/.config/systemd/user/, enabled 2026-12-26 02:00: predict
  mode on the four tray scripts. ExecCondition: skipped when the minimum-clock files aren't writable (root step 320
  makes them writable at every boot; 318 only until reboot). ExecStopPost puts both minimums back to the hardware
  minimum. Stop: `systemctl --user disable --now alta-clockmgr`.
- First 24 min: npu_status.py 3.5 ms per wake (96% predicted), fpga_status.py 5.4 ms, gpu_status.py 12.8 ms,
  sram_status.py 47.5 ms (outlasts the 30 ms cap); A73 cluster raised 5.6% of the time, A53 0.6%.
- Clock-change cost study: `clkcost/README.md`.

## uclamp mode (2026-12-26, Jordan: "add the uclamp mode"; needs the full-upgrade kernel 6.12.73-alta-up1)
alta-up1 has `CONFIG_UCLAMP_TASK`, so the "Why not uclamp" reason above no longer holds there. `--uclamp-min N`
(0-1024) sets each target thread's `uclamp.min` to N when the manager starts watching it (`sched_setattr`, no root:
same owner) and puts back the value it had when the manager exits (a 0 request is reset to the default, not left as
an explicit 0). A target that exits takes its clamp with it. Effect: whenever the thread runs, schedutil picks a high
clock for its cluster, and the scheduler keeps it on an A73 (a 1024 clamp doesn't fit an A53). With `--mode predict`
the cluster is still pre-raised before predicted wake-ups, so the ~1 ms clock change doesn't land inside the
wake-up; with `--mode observe` only the clamp acts. On a kernel without uclamp the call fails once with a message
and the manager carries on without it. If the manager is killed with SIGKILL, the clamps stay until the targets
restart.

Comparison on alta-up1 with uclampset (`ab-up1/README.md`, wake test, 100 wakes every 500 ms):

| setup | median | p90 |
|---|---|---|
| nothing | 7.9 ms | 10.3 ms |
| manager, predict | 4.0 ms | 8.2 ms |
| uclamp.min 1024 only | 4.6 ms | 5.2 ms |
| both | 3.9 ms | 4.6 ms |

Functional test: a target's uclamp.min went 0 -> 1024 while watched and back to 0 at exit (`uclampset -p`).
Old binary kept as `clockmgr.pre-uclamp.bin`, old source `clockmgr.c.pre-uclamp`.

**The manager's own uclamp mode, A/B** (`ab-up1/ucl-ab.sh`, `ab-up1/ucl-20261226-170628/`, 17:06-17:24, alta-up1,
settle 100, EAS off; runs in ABBA order):

Wake test (wakebench, 100 wakes every 500 ms; with the earlier `run-20261226-145752` U runs added, 4 runs each for the first two rows):

| setup | median | p90 per run |
|---|---|---|
| manager, predict | 3.80-3.97 ms | 8.20, 8.67, 8.92, 3.87 ms |
| manager, predict + `--uclamp-min 1024` | 3.78-3.88 ms | 4.20, 4.96, 3.86, 4.03 ms |
| manager, observe + `--uclamp-min 1024` (clamp only) | 3.99-4.07 ms | 4.57, 5.13 ms |

The manager alone had an 8-9 ms tail in 3 of 4 runs; with the clamp, all 4 stayed under 5 ms. The tail is wake-ups
on an A53: W1 (manager only, p90 8.9 ms) had 16 of 100 wake-ups on cpu1, while W6 (p90 3.9 ms) and every clamped run
were on cpu2-5 only. The clamp keeps the target on the A73s.

Tray apps (the service's real job, 180 s each, predict vs predict + clamp, wall time per wake-up, median):

| app | predict (T1, T4) | predict + clamp (T2, T3) |
|---|---|---|
| sram_status | 28.21, 28.45 ms | 28.21, 28.15 ms |
| gpu_status | 4.73, 4.67 ms | 4.73, 4.62 ms |
| npu_status | 2.52, 2.52 ms | 2.50, 2.52 ms |
| fpga_status | 3.86, 3.98 ms | 3.84, 3.92 ms |
| A53 clock writes | 69, 99 | 3, 3 |
| A73 time raised | 5.59, 5.15% | 5.42, 5.29% |

On the tray apps the difference is within 1% (noise): the predictive raise already catches them, and only rarely does
one land on an A53 (the A53 raises drop from 69-99 to 3, but those raises were already on time). The clamps were put
back after each run (`uclampset -p`: min 0 on all four). No measurable gain for what the service watches, and the
energy cost is unmeasured (no meter), so the service first stayed without it. **Jordan turned it on later the same
day:** `alta-clockmgr.service` runs with `--uclamp-min 1024` since 2026-12-26 18:55 (all four targets "uclamp.min
set", `uclampset -p` shows min 1024). It guards the A53 tail for the tray scripts too.
