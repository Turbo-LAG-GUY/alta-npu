# memwatch: warn before the Alta stalls in swap

Built 2026-11-29 at Jordan's request ("Build it for me"), after the CMA pool work. User level, no root, no NPU.

## What it does

`memwatchd` (C, ~3 MB, locked in RAM so it keeps working during the stall it warns about) samples the kernel every
second. Each sample has:
- memory levels from `/proc/meminfo`
- swap-in/out, major faults, refaults and direct-reclaim stalls from `/proc/vmstat`
- tasks waiting on I/O and I/O wait from `/proc/stat`
- a spawn probe: how long `/bin/true` takes to start, every 5 s. That is what a stall feels like.

From the last 5 s and 30 s it computes 13 features. A logistic model (`model.txt`) turns them into a risk that a
swap thrash starts within the next minute. Levels:

| level | meaning | what happens (`on-level`) |
|---|---|---|
| ok | | resumes anything it paused |
| watch | risk >= `watch` | logged in `events.log` |
| danger | risk >= `danger` | pauses the background helpers `alta-kb-index` and `alta-kb-embed-bg` if running (`systemctl --user freeze`, each with a 15 min automatic resume); a desktop notification if the level is still danger / thrashing 30 s later (`NOTIFY_HOLD_S`), at most 1 per 30 min (`NOTIFY_GAP_S`; 2026-12-02: was 10 min, no hold) |
| thrashing | happening now: >= 4 tasks waiting on I/O with >= 512 swap-ins or major faults/s, or starting a program takes >= 2 s | same as danger |

Going up is immediate; going down needs 15 s below the threshold. It never pauses the chat engine
(`alta-chat-engine`, which can have NPU jobs in flight) or anything not listed in `PAUSE_UNITS`.

## Commands

```
python3 ~/alta-npu/memwatch/memwatch.py status                        # now; exit 0 ok, 1 watch, 2 danger, 3 thrashing
python3 ~/alta-npu/memwatch/memwatch.py preflight --need-mb 1800 --pinned
        # before a big job: does it fit? --pinned = NPU/GPU buffers, which can't use the CMA pool's free part.
        # exit 0 fits, 1 tight (part of it goes to swap first), 2 not now. For scripts:
        #   memwatch.py preflight --need-mb 1800 --pinned || echo "expect swapping"
python3 ~/alta-npu/memwatch/memwatch.py report                        # data collected, thrash events, model score
python3 ~/alta-npu/memwatch/memwatch.py train                         # refit on collected data (see below)
journalctl --user -u alta-memwatch                                    # daemon messages
```
Live state for other programs: `/run/user/1000/memwatch/state.json` (and `level`, one word), rewritten every second.

## The model

- **Now: `bootstrap-observe-20261129`.** It is fitted on the only history there is: 208 one-second `npu-observe`
  captures from the NPU/LLM runs (26,576 samples). 9 of those captures stalled, which shows as the observer missing
  samples for over 8 s (it got 117 of 780 samples during the 2026-11-23 stall). The history has MemAvailable and
  CmaFree only, so this model uses one feature: memory outside the CMA pool.
  - Leave-one-day-out AUC 0.834.
  - At danger (0.80, below ~637 MB): warned before 8 of 9 stalls, median 39 s ahead, false alarm in 4.5% of calm
    runs.
  - At watch (0.30, below ~1078 MB): 158 s ahead, 14% false alarms.
  - The fall rate added nothing out of sample. MemAvailable alone overlaps: calm runs also went down to ~230 MB.
- **Next: `memwatch.py train`.** It replays every data file through `memwatchd --replay`, so the features come from
  the same code as live. It labels thrash events from the daemon's own thrashing flag (on for >= 5 of 10 s) and fits
  all 13 features. It installs the result only if it beats the current model on held-out boots; the old model is kept
  as `model.txt.<time>`. It needs 3 thrash events in 2 or more boot files, and refuses before that. Run it after a few
  stalls have been recorded.

## Files

| path | what |
|---|---|
| `memwatchd.c`, `bin/memwatchd` | the daemon (`install.sh` builds it) |
| `memwatch.py` | status, preflight, bootstrap, train, report |
| `on-level` | the hook; settings in `~/.config/alta-memwatch.conf` (`PAUSE_UNITS`, `NOTIFY`, `NOTIFY_GAP_S`, `NOTIFY_HOLD_S`, `MAX_PAUSE_MIN`) |
| `model.txt` | current model (plain text: bias, weights, thresholds) |
| `alta-memwatch.service`, `install.sh` | user unit; `install.sh --remove` takes it out |
| `test.sh` | offline tests: features, fake `/proc`, hook, status/preflight, trainer (45 checks) |
| `~/Documents/AI_Projects/memwatch-data/` | raw samples, one CSV per daemon start (~21 MB/day, oldest pruned above 2 GB), and `events.log`. On the SD card, so its writes never compete with swap on the eMMC. |

## Limits

- The starting model only knows memory level, and it learned from NPU/LLM runs. A browser filling memory slowly
  looks the same to it; the trained model should do better with swap-in and refault rates.
- Linger is off, so the user service runs while you have a session (the xrdp one counts).
- No PSI (`/proc/pressure`) in this kernel; the probe and I/O-wait features stand in for it.
