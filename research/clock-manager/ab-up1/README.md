# Comparisons on the full-upgrade kernel 6.12.73-alta-up1 (2026-12-26)

Jordan 2026-12-26: "yes run the comparisons on this kernel" (findings section 7, items d and f). No NPU, no
/dev/alta-sram. Tools: `ab-run.sh` (the whole run, detached), `emsample.py` (kernel-energy-model estimate),
`soak.py` (clock-change stress test with checked results), `summarize.py`; wake test =
`../../axi-sram-pagetables/hotcode/wakebench.py --cpu-hist`. The two kernel knobs came from root step 322 (watcher,
this boot only). Results: `run-20261226-145752/` (`SUMMARY.md`, raw JSON/TSV, `run.log`).

## Results

**uclamp vs the clock manager** (tray-like wake test: 100 wakes every 500 ms; two runs each, ABBA order)

| setup | median | p90 |
|---|---|---|
| nothing | 7.9 ms | 10.3 ms |
| clock manager (predict, raises the cluster minimum) | 4.0 ms | 8.2 ms |
| uclamp.min 1024 on the task (no manager) | 4.6 ms | 5.2 ms |
| both | 3.9 ms | 4.6 ms |

uclamp alone removes the slow tail without any manager. Both together are the fastest and steadiest. The energy
numbers from this part are unusable: the board's background load was still falling after boot (same setup, 27.9 J
vs 11.3 J).

**Energy-aware scheduling (EAS) off vs on** (normal desktop, 150 s per phase, 0/1/1/0; tray apps timed by the
clock manager in observe mode, so no boosts)

| | EAS off | EAS on |
|---|---|---|
| energy-model estimate, desktop | 141 mW (146, 135) | 110 mW (110, 111) |
| busy CPU-seconds A53 / A73 | 20 / 35 | 50 / 16 |
| wake test median / p90 | 7.6 / 15.5 ms (87% on A73) | 23.3 / 26.2 ms (2% on A73) |
| npu_status.py per wake | 4.3 ms | 12.5 ms |
| fpga_status.py / gpu_status.py | 8.5 / 7.2 ms | 12.1 / 9.2 ms |
| sram_status.py | 48.0 ms | 45.6 ms |

EAS moves light work to the A53s: about 30 mW less in the model (dynamic power only, coefficients borrowed from
hi3660; a fraction of the board's few watts), but short wake-ups get up to 3x slower. **Keep EAS off** (the default
in the 47 entry). If it is ever wanted, it needs uclamp.min on the interactive tasks to keep them on the A73s.

**Clock settle wait** (`g12a.cpu_clk_settle_us`: the clock driver's 100 us waits)

| settle | A73 cost per change | A53 cost per change | 10-minute soak |
|---|---|---|---|
| 100 us (stock) | 1.54 ms | 0.82 ms | - |
| 20 us | 1.07 ms (-31%) | 0.40 ms (-51%) | PASS: 39,328 + 28,603 changes, 5,146 loaded upward changes, 1.81 M checks, 0 wrong, 0 kernel errors |
| 5 us | 1.00 ms (-35%) | 0.32 ms (-61%) | PASS: 39,317 + 29,160 changes, 4,921 loaded upward changes, 1.82 M checks, 0 wrong, 0 kernel errors |

Most of the gain comes at 20 us; 5 us adds little. The A73's remaining ~1 ms is not the settle waits (likely the
sys_pll relock). The soak loads all six cores right across each upward change (all cores busy 10-30 ms, idle
40-160 ms, both clusters' minimum raised at the start of each busy window, half the time to the top clock), with every
result checked (sha256 of a fixed buffer). The FPGA hang watcher (Tang Nano recorder) stayed quiet through both
soaks: ~3,700 records over the run, no incidents. The recorder's own view (read-only dump, 15:20-15:47): 1 s records with no gaps, kerr/gerr 0, no stall; during the soaks all-core busy ~21% (by design: 10-30 ms busy / 40-160 ms idle), peak 44.6 C (+5-6 C). 10 minutes is about 68,000 changes per run: evidence, not a long-term proof.

**One-hour soak at 20 us** (`soak-hour.sh 20 3600`, 16:05:38-17:05:39, `soak-20261226-160538-settle20/`): **PASS**.
290,565 A53 + 201,002 A73 clock changes (81 / 56 per second), 59,900 forced upward changes of which 30,612 changed the
clock under load, 10,861,322 checks, 0 wrong, all six workers exited 0, 0 kernel errors (journal empty at warning level).
That is about 7x the two 10-minute soaks together. The FPGA session's recorder took ~4,700 records over the hour: no
incidents, no new warnings. The Tang Nano recorder's own view (read-only dump): 3,602 consecutive 1 s records (spacing
0.94-1.07 s, no gaps), kerr/gerr 0, no stall, the hang predictor never warned; peak 46.1 C (mean 39.0 vs 33.7 C idle),
all-core busy ~22% (14-46%), no swap growth. After step 324 the board ran Astroneer (Steam + Proton + DXVK under FEX on the Mali, 2026-12-26 ~18:55-19:35, swap
up to ~3.6 GB used) at settle 20 us with no freeze. The only kernel warning beyond panfrost's shrinker lines was one
kswapd0 order-0 page allocation failure in zswap writeback (memory pressure, not the clock).

**Also found:** on alta-up1 the governor no longer uses the A73's 500 MHz step (0.0 s since boot). The energy model
marks it inefficient (same 731 mV as 1000 MHz), and schedutil skips inefficient steps. On the old kernel 1000<->500 was
19% of all A73 changes.

## Next (Jordan decides)
1. Settle wait 20 us at boot: add `g12a.cpu_clk_settle_us=20` to the 47 entry's command line (root step). The hour
   soak at 20 us passed (~490 k changes, 0 wrong). DONE: root step 324 (Jordan ran it 17:51): alta-up1 starts with
   settle 20 us, and it is 20 now; check-up1.sh expects the command line's value.
2. DONE 2026-12-26: `clockmgr --uclamp-min N` (see ../README.md, "uclamp mode"). A/B `ucl-20261226-170628/`: it removes
   the wake test's 8-9 ms tail (p90 under 5 ms in 4 of 4 runs vs 1 of 4), but on the four tray apps it is within 1%.
   The service first ran without it; Jordan had `--uclamp-min 1024` added to it at 18:55 the same day.
3. EAS stays off.
