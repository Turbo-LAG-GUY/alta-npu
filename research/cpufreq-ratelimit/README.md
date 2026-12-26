# schedutil rate_limit_us on the A311D (2026-12-24)

Found while looking for "repeating" work for the AXI SRAM v3 ideas: the frequency-governor threads use about 22% of a
core (sugov:0 A53 ~12%, sugov:2 A73 ~10%) because each speed change costs ~1.1 ms of CPU (likely the PLL relock wait;
the pwm-regulators have no settling time), with ~100 changes/s per cluster. Boot value: rate_limit_us = 75.
Jordan set test values by hand (reset at reboot).

| rate_limit_us | governor CPU | changes/s | 5 ms burst after 300 ms idle, A53 / A73 (`burst.c`, median of 25) |
|---|---|---|---|
| 75 (boot) | 12.1 + 10.2% | 110 + 96 | +0.13 ms (1.03x) / +0.25 ms (1.05x) |
| 2000 | 11.7 + 9.4% (40 s) | 110 + 99 | not run: no overhead change (changes come ~10 ms apart, so 2 ms never binds) |
| 20000 | 3.9 + 3.5% | 33 + 36 | +3.6 ms (1.73x, p90 13.6) / +2.0 ms (1.40x, p90 11.5) |

30 ms bursts: 75 -> +0.13 / +0.40 ms; 20000 -> +2.2 / +0.3 ms. Results in `results/`. One run each, desktop load ~1.7.
Verdict: 20000 frees ~15% of one core (~2.5% of the CPU) but makes short bursts (input, a frame after a pause)
1.4-1.7x slower; 75 ramps almost at once. Recommendation: keep 75 (Jordan's FPS goals; see cpu-awake-fps memory).
