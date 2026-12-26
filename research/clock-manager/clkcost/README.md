# Where a CPU clock change's ~1 ms goes (2026-12-26, findings section 7 item 4)

Jordan 2026-12-26: "let's run through this a-f" (research/axi-sram-v3-findings.md section 7).

## Measured: one forced change, timed from user space (`clkcost.c`, no root, needs root step 318/320)
With schedutil and cpufreq-dt (no fast switch), raising `scaling_min_freq` above the current clock applies the new
clock synchronously in the writing thread (cpufreq_set_policy -> sugov_limits -> __cpufreq_driver_target ->
clk_set_rate + the PWM regulator), so the write's duration is the change's CPU cost. Board idle apart from the
desktop; the clock manager service was stopped during the run.

| cluster | transitions measured | samples | median cost per change |
|---|---|---|---|
| A73 (policy2, cpub_clk on sys_pll) | 25 of 28 pairs | 67 | **1.51 ms** (pair medians 1.0-2.0 ms) |
| A53 (policy0, cpu_clk on sys1_pll) | 16 of 21 pairs | 90 | **0.86 ms** (pair medians 0.8-1.1 ms) |

(`a73.tsv`, `a53.tsv`: many tries were skipped because the governor moved the clock between the setup and the timed
write; minimums of 30-200 us in a few rows are such races, not real changes.)

## How often: the governor's own changes since boot
`cpufreq/policyN/stats` over 8.4 h of uptime: A53 3.16 M changes (104 a second), A73 1.76 M (58 a second); 138 a
second on each cluster in a 20 s sample with the desktop busier. At the costs above that is **~9% of one A53 and ~9%
of one A73, all the time**, spent spinning inside the clock driver in the governor's deadline-class kthreads (so it
also delays whatever else wanted that CPU). This is most of the "governor threads use 27% + 11% of a core" seen
2026-12-24.

Most frequent transitions since boot:
- A53: 1800 <-> 2016 MHz 26% of all changes (1001 vs 1011 mV: the top two clocks dither), 2016 <-> 1000 15%,
  2016 <-> 500 14%.
- A73: 1000 <-> 500 MHz 19% (both 731 mV: same voltage), 2208 <-> 1000 12%, 1398 <-> 1608 8%.

## Why: busy-waits in the meson clock driver (drivers/clk/meson/g12a.c, 6.12.73)
- `g12a_cpu_clk_mux_notifier_cb`: `udelay(100)` on PRE and POST rate change. Registered on cpub_clk, cpub_clk_dyn
  and (A53) cpu_clk.
- `g12a_cpu_clk_postmux_notifier_cb`: parks the CPU on the 24 MHz crystal, `udelay(100)`, and `udelay(100)` again
  on POST.
- `g12a_sys_pll_notifier_cb` (sys_pll for the A73s, sys1_pll for the A53s): moves the CPU to the dyn path,
  `udelay(100)`; after the PLL relock moves it back, `udelay(100)`.
- `clk_hw_set_parent()` inside those notifiers sends PRE/POST notifications down the tree again, so the mux
  notifier's 100 us waits run more than once per change.
- The PLL relock itself: `meson_clk_pll_wait_lock` polls every 20 us.

So a PLL change spins through roughly 6-8 x 100 us plus the lock wait, which fits 0.86-1.5 ms. Voltage adds no
software wait: both CPU regulators (pwm-regulator, vddcpu_a/b) have no `regulator-ramp-delay` or settling time.

The device tree's `clock-latency` is 50000 ns (50 us), 20-30x below the real cost. Linux 6.12 derives schedutil's
default `rate_limit_us` as 1.5 x that, hence the 75 us. Earlier tests (research/cpufreq-ratelimit) found 2,000 us
changed nothing and 20,000 us slowed short bursts, so the rate limit isn't the lever.

## What would cut it (for the full-upgrade kernel, item b)
1. **Shorter notifier waits, runtime-tunable:** a kernel patch adding a parameter (default 100 us, so nothing
   changes until set) for the g12a CPU clock notifiers' delays, then an A/B test: 100 vs 20 vs 5 us. Each run =
   per-change cost (clkcost) + a stability soak (rapid clock flipping under CPU checksum loops and memtester; any
   glitch shows as a wrong checksum or a hang). The mux only needs a few cycles of the slowest input (24 MHz =
   42 ns), so 100 us looks very conservative, but a glitching CPU clock can hang the board: test first, decide after.
2. **Drop the A73's 500 MHz step (device tree):** same voltage as 1000 MHz, so it saves almost no power (idle CPUs
   gate their clock anyway). It removes the most common A73 transition (19% of changes). Also consider dropping the
   A53's 1800 MHz step (the 1800 <-> 2016 dither, 26% of A53 changes; 10 mV apart).
3. **A true `clock-latency`** (~1,500,000 ns) for honesty. It would only move the default rate limit to ~2 ms, which
   the earlier test found changes nothing.
