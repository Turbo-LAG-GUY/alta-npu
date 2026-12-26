#!/usr/bin/env python3
"""wakebench: a status-script-like wake-up, timed (idea 3 prototype, 2026-12-25).

Every wake does what the tray scripts do on a refresh: read ~40 small /proc and /sys files, parse them into a dict,
a JSON round trip, and a few formatted lines. Between wakes it sleeps; with --evict-mib it first streams a buffer far
bigger than the L2 through the caches, so every wake starts cache-cold (the case where code in the SRAM can help).
Prints one JSON line: median / p10 / p90 / mean wake time in microseconds, plus SRAMTEXT_MODE.

  python3 wakebench.py --n 300 --gap-ms 20 --evict-mib 8
  python3 wakebench.py --n 2000 --gap-ms 1 --evict-mib 0 --dump-maps maps.txt   # for profiling (perf record)
"""
import argparse
import glob
import json
import os
import statistics
import time

FILES = (sorted(glob.glob("/sys/module/alta_sram/parameters/*"))
         + ["/proc/meminfo", "/proc/loadavg", "/proc/stat", "/proc/self/status", "/proc/vmstat"]
         + sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")))


def refresh():
    d = {}
    for p in FILES:
        try:
            with open(p) as f:
                t = f.read()
        except OSError:
            continue
        key = p.replace("/sys/", "").replace("/proc/", "proc.").replace("/", ".")
        if "\n" in t.strip():
            sub = {}
            for line in t.splitlines():
                parts = line.replace(":", " ").split()
                if len(parts) >= 2:
                    try:
                        sub[parts[0]] = int(parts[1])
                    except ValueError:
                        sub[parts[0]] = parts[1]
            d[key] = sub
        else:
            v = t.strip()
            try:
                d[key] = int(v)
            except ValueError:
                d[key] = v
    s = json.dumps(d, sort_keys=True)
    back = json.loads(s)
    lines = [f"{k:>40}: {v}" for k, v in sorted(back.items()) if not isinstance(v, dict)]
    mem = back.get("proc.meminfo", {})
    lines.append(f"free {mem.get('MemFree', 0) // 1024} MiB of {mem.get('MemTotal', 0) // 1024} MiB")
    return len(s) + sum(map(len, lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--gap-ms", type=float, default=20)
    ap.add_argument("--period-ms", type=float, default=0,
                    help="wake on a steady tick (like a GLib timer) instead of sleeping --gap-ms after each wake")
    ap.add_argument("--evict-mib", type=int, default=8)
    ap.add_argument("--dump-maps")
    ap.add_argument("--cpu-hist", action="store_true",
                    help="also count which CPU each wake ran on (read after the timed part)")
    a = ap.parse_args()
    if a.dump_maps:
        with open("/proc/self/maps") as f, open(a.dump_maps, "w") as o:
            o.write(f.read())
    src = bytearray(a.evict_mib << 20)
    dst = bytearray(a.evict_mib << 20)
    times = []
    hist = {}
    tick = time.monotonic()
    for i in range(a.warm + a.n):
        if a.evict_mib:
            dst[:] = src
        if a.period_ms:
            tick += a.period_ms / 1000
            time.sleep(max(0.0, tick - time.monotonic()))
        else:
            time.sleep(a.gap_ms / 1000)
        t0 = time.perf_counter_ns()
        refresh()
        t1 = time.perf_counter_ns()
        if i >= a.warm:
            times.append((t1 - t0) / 1000)
            if a.cpu_hist:
                with open("/proc/self/stat") as f:
                    cpu = int(f.read().rsplit(")", 1)[1].split()[36])
                hist[cpu] = hist.get(cpu, 0) + 1
    times.sort()
    q = lambda f: times[min(len(times) - 1, int(f * len(times)))]
    extra = {"cpu_hist": dict(sorted(hist.items()))} if a.cpu_hist else {}
    print(json.dumps({**extra, "mode": os.environ.get("SRAMTEXT_MODE", "off"), "cpu": os.sched_getaffinity(0).__repr__(),
                      "n": len(times), "median_us": round(statistics.median(times), 1), "p10_us": round(q(0.1), 1),
                      "p90_us": round(q(0.9), 1), "mean_us": round(statistics.fmean(times), 1)}))


if __name__ == "__main__":
    main()
