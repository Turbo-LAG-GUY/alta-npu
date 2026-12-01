#!/usr/bin/env python3
"""Summarise b1-counters.sh results.txt: one row per scene x condition, then hog vs spin per scene."""
import sys
from collections import OrderedDict


def parse(path):
    rows = []
    for line in open(path):
        if not line.startswith("RESULT mali_prof"):
            continue
        kv = dict(t.split("=", 1) for t in line.split()[2:] if "=" in t)
        scene, _, cond = kv.get("label", "?|?").partition("|")
        kv["scene"], kv["cond"] = scene, cond
        rows.append(kv)
    return rows


def f(kv, k, default=float("nan")):
    try:
        return float(kv[k])
    except (KeyError, ValueError):
        return default


def main():
    rows = parse(sys.argv[1])
    cols = [("fps", "fps", "{:.0f}"), ("mhz", "MHz", "{:.0f}"), ("busy", "busy%", "{:.0f}"),
            ("js0_jobs", "js0 jobs", "{:.0f}"), ("js1_jobs", "js1 jobs", "{:.0f}"),
            ("js0_wait_read_pct", "js0 rd%", "{:.2f}"), ("js1_wait_read_pct", "js1 rd%", "{:.2f}"),
            ("js0_wait_read_cy_per_job", "js0 rd cy/job", "{:.0f}"),
            ("js1_wait_read_cy_per_job", "js1 rd cy/job", "{:.0f}"),
            ("rd_lat_cy", "rd lat cy", "{:.0f}"), ("rd_lat_ns", "rd lat ns", "{:.0f}"),
            ("rd_stall_pct", "rd stall%", "{:.1f}"), ("rd_mb", "rd MB", "{:.0f}"), ("starve_pct", "starve%", "{:.1f}")]
    for kv in rows:
        mhz = f(kv, "mhz")
        span = f(kv, "span_ms")
        kv["busy"] = 100 * f(kv, "gpu_active_cy") / (span * mhz * 1e3) if mhz > 0 and span > 0 else float("nan")
        kv["rd_lat_ns"] = f(kv, "rd_lat_cy") / mhz * 1e3 if mhz > 0 else float("nan")
    w = max([len(r["scene"]) for r in rows] + [10])
    print(f"{'scene':<{w}} {'cond':<5} " + " ".join(f"{h:>13}" for _, h, _ in cols))
    for kv in rows:
        cells = []
        for k, _, fmt in cols:
            v = kv[k] if k in ("busy", "rd_lat_ns") else f(kv, k)
            cells.append(f"{fmt.format(v):>13}")
        print(f"{kv['scene']:<{w}} {kv['cond']:<5} " + " ".join(cells))

    by = OrderedDict()
    for kv in rows:
        by.setdefault(kv["scene"], {})[kv["cond"]] = kv
    print("\nDDR load effect per scene (hog vs spin; spin = same cores kept busy without memory traffic):")
    print(f"{'scene':<{w}} {'fps spin':>9} {'fps hog':>8} {'fps x':>6} {'lat ns spin':>11} {'lat ns hog':>10} "
          f"{'js0 rd% s/h':>13} {'js1 rd% s/h':>13} {'js1 rd cy/job s/h':>18}")
    for scene, d in by.items():
        if "spin" not in d or "hog" not in d:
            continue
        s, h = d["spin"], d["hog"]
        fx = f(h, "fps") / f(s, "fps") if f(s, "fps") > 0 else float("nan")
        print(f"{scene:<{w}} {f(s, 'fps'):>9.0f} {f(h, 'fps'):>8.0f} {fx:>6.2f} {s['rd_lat_ns']:>11.0f} "
              f"{h['rd_lat_ns']:>10.0f} {f(s, 'js0_wait_read_pct'):>6.2f}/{f(h, 'js0_wait_read_pct'):<6.2f} "
              f"{f(s, 'js1_wait_read_pct'):>6.2f}/{f(h, 'js1_wait_read_pct'):<6.2f} "
              f"{f(s, 'js1_wait_read_cy_per_job'):>8.0f}/{f(h, 'js1_wait_read_cy_per_job'):<8.0f}")


if __name__ == "__main__":
    main()
