# alta-up1 comparisons: run-20261226-145752

Wake test = wakebench.py, 100 wakes every 500 ms (tray-script-like refresh). Energy = the kernel energy model's estimate (dynamic power only, coefficients borrowed from hi3660), not watts. Two runs per setup, ABBA order.

## U. uclamp vs the clock manager

**The energy and clock-change columns of U are NOT usable:** the board was still settling after boot and its background load fell during U (the two plain runs: 27.9 J and 11.3 J, 140 and 45 A53 changes/s). The wake times are consistent between the ABBA pairs and stand.

| setup | median ms | p90 ms | mean ms | on A73 | model energy J (55 s) | clock changes/s A53 / A73 | manager |
|---|---|---|---|---|---|---|---|
| plain | 7.83 | 16.61 | 10.23 | 78% | 19.6 | 92 / 60 |  |
| mgr | 3.94 | 8.44 | 5.11 | 78% | 23.0 | 99 / 73 | A53 raised 0.57%, A73 raised 1.50%; A53 raised 0.58%, A73 raised 1.48% |
| uclamp | 4.60 | 5.21 | 4.73 | 100% | 14.2 | 52 / 52 |  |
| both | 3.85 | 4.58 | 4.53 | 100% | 21.3 | 69 / 89 | A53 raised 0.00%, A73 raised 1.84%; A53 raised 0.00%, A73 raised 2.02% |

## E. energy-aware scheduling off (0) vs on (1)

Normal desktop, 150 s per phase, clock manager in observe mode (no boosts) timing the tray apps.

| EAS | model avg mW (desktop) | busy CPU-s A53 / A73 | mean clock A53 / A73 MHz | clock changes/s A53 / A73 | wake test median / p90 ms | wake test on A73 |
|---|---|---|---|---|---|---|
| 0 | 141 | 20.1 / 34.7 | 636 / 1144 | 28 / 29 | 7.63 / 15.48 | 87% |
| 1 | 110 | 49.7 / 16.0 | 750 / 1154 | 35 / 31 | 23.30 / 26.18 | 2% |

Tray apps per wake (observe mode, median wall time in ms, average of the two phases):

| app | EAS 0 | EAS 1 |
|---|---|---|
| FPGAs/tools/fpga_status.py | 8.5 | 12.1 |
| npu-status/gpu_status.py | 7.2 | 9.2 |
| npu-status/npu_status.py | 4.3 | 12.5 |
| npu-status/sram_status.py | 48.0 | 45.6 |

## S. clock settle wait (g12a.cpu_clk_settle_us)

Cost of one forced clock change (clkcost, sample-weighted median of the per-transition medians):

| settle us | A73 ms per change (samples) | A53 ms per change (samples) | soak |
|---|---|---|---|
| 100 | 1.54 (122) | 0.82 (131) | - |
| 20 | 1.07 (126) | 0.40 (124) | PASS: 600 s, 39328 + 28603 clock changes, 5146 loaded raises, 1807730 checks, 0 wrong, 0 kernel errors |
| 5 | 1.00 (131) | 0.32 (111) | PASS: 600 s, 39317 + 29160 clock changes, 4921 loaded raises, 1822388 checks, 0 wrong, 0 kernel errors |

## Run log (tail)

```
2702.61 S settle=20 clkcost done
3303.93 S settle=20 soak: {"settle_us": 20, "secs": 600, "forced_raises": 9984, "raise_write_median_us": 384, "raises_that_changed_clock": 5146, "clock_changes": {"A53": 39328, "A73": 28603}, "clock_changes_per_s": {"A53": 66, "A73": 48}, "checks_ok": 1807730, "checks_bad": 0, "workers_reported": 6, "workers_exitcodes": [0, 0, 0, 0, 0, 0], "kernel_errors": [], "pass": true}
3440.49 S settle=5 clkcost done
4041.76 S settle=5 soak: {"settle_us": 5, "secs": 600, "forced_raises": 9984, "raise_write_median_us": 289, "raises_that_changed_clock": 4921, "clock_changes": {"A53": 39317, "A73": 29160}, "clock_changes_per_s": {"A53": 66, "A73": 49}, "checks_ok": 1822388, "checks_bad": 0, "workers_reported": 6, "workers_exitcodes": [0, 0, 0, 0, 0, 0], "kernel_errors": [], "pass": true}
4042.39 all done
4042.58 restored: knobs requested back to eas 0 / settle 100, minimums at the hardware minimum, alta-clockmgr started
```
