#!/usr/bin/env python3
"""emsample: estimate CPU energy from the kernel's own energy model while something runs (2026-12-26, alta-up1 A/B).
Every --dt seconds: per-CPU busy time (/proc/stat) and each cluster's current clock; energy += busy x P(clock), with
P computed the way the kernel does (drivers/opp/of.c: coefficient x mV^2 x MHz / 1e6 = uW) from the device tree's
dynamic-power-coefficient and OPP voltages. Dynamic power only (no idle/leakage), and the coefficients are borrowed
from hi3660 (same cores): this is what the scheduler believes, not watts. Also counts clock changes per second.
Runs until SIGTERM/SIGINT or --secs, then prints one JSON line.
  python3 emsample.py --secs 60 [--dt 0.05]
"""
import argparse
import json
import os
import signal
import struct
import time

CPU = "/sys/devices/system/cpu"


def be32(p):
    return struct.unpack(">I", open(p, "rb").read()[:4])[0]


def opp_mv(node):
    """kHz -> mV for the OPP table a CPU's DT node points at."""
    ph = be32(f"{node}/operating-points-v2")
    dt = "/proc/device-tree"
    for t in os.listdir(dt):
        tp = f"{dt}/{t}"
        if t.startswith("opp-table") and os.path.exists(f"{tp}/phandle") and be32(f"{tp}/phandle") == ph:
            tab = {}
            for o in os.listdir(tp):
                op = f"{tp}/{o}"
                if o.startswith("opp-") and os.path.isdir(op):
                    hz = struct.unpack(">Q", open(f"{op}/opp-hz", "rb").read()[:8])[0]
                    tab[hz // 1000] = be32(f"{op}/opp-microvolt") // 1000
            return tab
    raise SystemExit(f"emsample: no OPP table for {node}")


def setup():
    clusters = {}
    for pol in sorted(os.listdir(f"{CPU}/cpufreq")):
        if not pol.startswith("policy"):
            continue
        cpus = [int(c) for c in open(f"{CPU}/cpufreq/{pol}/related_cpus").read().split()]
        node = os.path.realpath(f"{CPU}/cpu{cpus[0]}/of_node")
        coeff = be32(f"{node}/dynamic-power-coefficient")
        mv = opp_mv(node)
        power = {khz: coeff * v * v * (khz // 1000) / 1e6 for khz, v in mv.items()}   # uW per busy CPU
        name = "A73" if coeff >= 300 else "A53"
        clusters[name] = {"pol": pol, "cpus": cpus, "power_uw": power}
    return clusters


def busy_ticks():
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                v = line.split()
                n = [int(x) for x in v[1:9]]
                out[int(v[0][3:])] = n[0] + n[1] + n[2] + n[5] + n[6] + n[7]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=0)
    ap.add_argument("--dt", type=float, default=0.05)
    a = ap.parse_args()
    cl = setup()
    hz = os.sysconf("SC_CLK_TCK")
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    fds = {k: os.open(f"{CPU}/cpufreq/{c['pol']}/scaling_cur_freq", os.O_RDONLY) for k, c in cl.items()}
    trans0 = {k: int(open(f"{CPU}/cpufreq/{c['pol']}/stats/total_trans").read()) for k, c in cl.items()}

    def freqs():
        return {k: int(os.pread(fd, 32, 0)) for k, fd in fds.items()}

    def pw(k, khz):
        p = cl[k]["power_uw"]
        return p[khz] if khz in p else p[min(p, key=lambda x: abs(x - khz))]

    t0 = prev_t = time.monotonic()
    prev_b, prev_f = busy_ticks(), freqs()
    energy = {k: 0.0 for k in cl}
    busy = {k: 0.0 for k in cl}
    mhz_time = {k: 0.0 for k in cl}
    while not stop and (not a.secs or time.monotonic() - t0 < a.secs):
        time.sleep(a.dt)
        t, b, f = time.monotonic(), busy_ticks(), freqs()
        for k, c in cl.items():
            p = (pw(k, prev_f[k]) + pw(k, f[k])) / 2
            for cpu in c["cpus"]:
                d = (b[cpu] - prev_b[cpu]) / hz
                busy[k] += d
                energy[k] += d * p
            mhz_time[k] += (t - prev_t) * prev_f[k] / 1000
        prev_t, prev_b, prev_f = t, b, f
    secs = prev_t - t0
    trans = {k: int(open(f"{CPU}/cpufreq/{c['pol']}/stats/total_trans").read()) - trans0[k] for k, c in cl.items()}
    tot = sum(energy.values()) / 1e6
    print(json.dumps({
        "secs": round(secs, 2),
        "model_energy_J": {k: round(v / 1e6, 3) for k, v in energy.items()},
        "model_total_J": round(tot, 3),
        "model_avg_mW": round(1000 * tot / secs, 1) if secs else None,
        "busy_cpu_s": {k: round(v, 2) for k, v in busy.items()},
        "mean_clock_mhz": {k: round(v / secs) for k, v in mhz_time.items()} if secs else None,
        "clock_changes_per_s": {k: round(v / secs, 1) for k, v in trans.items()} if secs else None,
    }))


if __name__ == "__main__":
    main()
