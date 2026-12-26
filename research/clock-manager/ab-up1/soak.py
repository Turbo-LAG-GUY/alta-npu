#!/usr/bin/env python3
"""soak: hammer CPU clock changes while every core checks its own results (settle-wait A/B, 2026-12-26).
Why: g12a.cpu_clk_settle_us shortens the clock driver's 100 us waits. Those waits sit between the voltage change and
the new clock, so they may also give the PWM CPU regulator time to settle: a short wait could undervolt the CPU on
an upward change. This loads every core right across upward changes and checks each result.
  - a shared schedule of cycles (same seed in every process, CLOCK_MONOTONIC is system-wide): 10-30 ms busy, then
    40-160 ms idle (long enough for the governor to bring the clock down), on every core at once.
  - 6 workers, one pinned per CPU: during each busy window, sha256 of a fixed 256 KiB buffer, compared with the
    known digest.
  - the forcer raises both clusters' minimum clock at the very start of each busy window (half the time to the top
    clock, the biggest voltage step, else a random step) and drops it at the window's end, through scaling_min_freq
    (root step 320 makes it writable); while idle the governor brings the clocks down step by step.
Every 10 s a line goes to --log (fsync'd, so a freeze leaves the last state on disk). At the end: minimums back to
the hardware minimum, one JSON line (checks, mismatches, dead workers, clock changes, new kernel errors).
  python3 soak.py --secs 600 --log soak.log
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import time

B = "/sys/devices/system/cpu/cpufreq"
POLS = (0, 2)
BAD = re.compile(r"Oops|BUG:|Internal error|SError|Unable to handle|rcu.*stall|watchdog|hung_task|Call trace", re.I)


def schedule(t0, secs):
    """(start, busy_end) of every cycle, identical in every process."""
    rnd, t, out = random.Random(20261226), t0 + 0.5, []
    while t < t0 + secs:
        busy, idle = rnd.uniform(0.010, 0.030), rnd.uniform(0.040, 0.160)
        out.append((t, t + busy))
        t += busy + idle
    return out


def sleep_until(t):
    d = t - time.monotonic()
    if d > 0:
        time.sleep(d)


def worker(cpu, t0, secs, q):
    os.sched_setaffinity(0, {cpu})
    buf = bytes(range(256)) * 1024
    want = hashlib.sha256(buf).digest()
    ok = bad = 0
    for start, busy_end in schedule(t0, secs):
        if time.monotonic() >= busy_end:
            continue
        sleep_until(start)
        while time.monotonic() < busy_end:
            if hashlib.sha256(buf).digest() == want:
                ok += 1
            else:
                bad += 1
    q.put((cpu, ok, bad))


def trans():
    return {p: int(open(f"{B}/policy{p}/stats/total_trans").read()) for p in POLS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=600)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    t_start_wall = time.strftime("%Y-%m-%d %H:%M:%S")
    freqs = {p: [int(x) for x in open(f"{B}/policy{p}/scaling_available_frequencies").read().split()] for p in POLS}
    hwmin = {p: int(open(f"{B}/policy{p}/cpuinfo_min_freq").read()) for p in POLS}
    fds = {p: os.open(f"{B}/policy{p}/scaling_min_freq", os.O_WRONLY) for p in POLS}
    settle = open("/sys/module/g12a/parameters/cpu_clk_settle_us").read().strip()
    q = mp.Queue()
    t0 = time.monotonic() + 1.0
    ws = [mp.Process(target=worker, args=(c, t0, a.secs, q), daemon=True) for c in range(os.cpu_count())]
    for w in ws:
        w.start()
    log = open(a.log, "a")

    def note(s):
        log.write(f"{time.monotonic():.1f} {s}\n")
        log.flush()
        os.fsync(log.fileno())

    note(f"soak start settle={settle} secs={a.secs}")
    rnd = random.Random(1)
    writes = 0
    wtimes = []
    sleep_until(t0)
    tr0 = trans()
    next_note = t0 + 10
    try:
        for start, busy_end in schedule(t0, a.secs):
            if time.monotonic() >= busy_end:
                continue
            sleep_until(start)
            for p in POLS:
                f = freqs[p][-1] if rnd.random() < 0.5 else rnd.choice(freqs[p][1:])
                t1 = time.perf_counter_ns()
                os.pwrite(fds[p], f"{f}\n".encode(), 0)
                wtimes.append((time.perf_counter_ns() - t1) / 1000)
                writes += 1
            sleep_until(busy_end)
            for p in POLS:
                os.pwrite(fds[p], f"{hwmin[p]}\n".encode(), 0)
            if time.monotonic() >= next_note:
                tr = trans()
                note(f"t={time.monotonic() - t0:.0f}s writes={writes} changes A53={tr[0] - tr0[0]} A73={tr[2] - tr0[2]} "
                     f"workers_alive={sum(w.is_alive() for w in ws)}")
                next_note += 10
    finally:
        for p in POLS:
            os.pwrite(fds[p], f"{hwmin[p]}\n".encode(), 0)
    res = {}
    for _ in ws:
        try:
            cpu, ok, bad = q.get(timeout=60)
            res[cpu] = (ok, bad)
        except Exception:
            break
    for w in ws:
        w.join(5)
    secs = time.monotonic() - t0
    tr = trans()
    klog = subprocess.run(["journalctl", "-k", "-o", "cat", "--no-pager", "--since", t_start_wall],
                          capture_output=True, text=True).stdout.splitlines()
    kbad = [l for l in klog if BAD.search(l)]
    wtimes.sort()
    out = {
        "settle_us": int(settle), "secs": round(secs), "forced_raises": writes,
        "raise_write_median_us": round(wtimes[len(wtimes) // 2]) if wtimes else None,
        "raises_that_changed_clock": sum(1 for w in wtimes if w > 300),
        "clock_changes": {"A53": tr[0] - tr0[0], "A73": tr[2] - tr0[2]},
        "clock_changes_per_s": {"A53": round((tr[0] - tr0[0]) / secs), "A73": round((tr[2] - tr0[2]) / secs)},
        "checks_ok": sum(v[0] for v in res.values()), "checks_bad": sum(v[1] for v in res.values()),
        "workers_reported": len(res), "workers_exitcodes": [w.exitcode for w in ws],
        "kernel_errors": kbad[:20],
    }
    out["pass"] = (out["checks_bad"] == 0 and len(res) == len(ws) and all(c == 0 for c in out["workers_exitcodes"])
                   and not kbad)
    note(f"soak end pass={out['pass']} bad={out['checks_bad']} kernel_errors={len(kbad)}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
