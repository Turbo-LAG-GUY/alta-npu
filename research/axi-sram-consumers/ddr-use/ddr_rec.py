#!/usr/bin/env python3
"""ddr_rec.py - who uses DDR bandwidth, second by second (AXI SRAM consumers, track B, 2026-11-30).

Reads the DRAM controller's bandwidth monitor (perf PMU meson_ddr_bw: total + 4 channels, each filtered to up to
3 AXI ports) with `perf stat -a -I`, next to CPU load per cluster, the Mali's devfreq clock and the busiest
processes; optionally the Mali counters too (mali_prof -i, needs root step 300). Needs root step 301
(perf_event_paranoid <= 0). No NPU, no root.

Usage: ddr_rec.py [-t SECONDS] [-i MS] [-o DIR] [-l LABEL] [--mali] [--chan PORTS ...] [-- CMD ...]
  --chan  four channel filters, ports joined by '+', e.g. --chan arm gpu nna vpu_read1+vpu_read2 (the default)
  CMD     record while it runs (else for -t seconds, or until Ctrl-C / SIGTERM)
Writes DIR/ddr.csv (one row per interval) and DIR/summary.txt; prints the summary.
"""
import argparse
import os
import signal
import statistics
import subprocess
import sys
import time

PERF = next((p for p in ("/usr/lib/linux-tools-6.8.0-149/perf", "/usr/bin/perf") if os.path.exists(p)), "perf")
PMU = "/sys/bus/event_source/devices/meson_ddr_bw"
DEVFREQ = "/sys/class/devfreq/ffe40000.gpu/cur_freq"
MALI_PROF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu-counters", "mali_prof")
CLUSTERS = {"a53": [0, 1], "a73": [2, 3, 4, 5]}


def cpu_times():
    t = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:]))
            t[int(f[0][3:])] = (sum(v) - v[3] - v[4], sum(v))  # busy (not idle / iowait), total
    return t


def cluster_load(a, b):
    out = {}
    for name, cpus in CLUSTERS.items():
        busy = sum(b[c][0] - a[c][0] for c in cpus if c in a and c in b)
        tot = sum(b[c][1] - a[c][1] for c in cpus if c in a and c in b)
        out[name] = 100.0 * busy / tot if tot else float("nan")  # % of the whole cluster
    return out


def proc_times():
    t = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
            comm = s[s.index("(") + 1:s.rindex(")")]
            f2 = s[s.rindex(")") + 2:].split()
            t[int(p)] = (comm, int(f2[11]) + int(f2[12]))
        except (OSError, ValueError, IndexError):
            pass
    return t


def top_procs(a, b, dt, n=3):
    hz = os.sysconf("SC_CLK_TCK")
    d = []
    for pid, (comm, tb) in b.items():
        if pid in a:
            d.append(((tb - a[pid][1]) / hz / dt * 100.0, comm, pid))
    d.sort(reverse=True)
    return [(c, round(p)) for p, c, _ in d[:n] if p >= 5]


def read_freq():
    try:
        return int(open(DEVFREQ).read()) / 1e6
    except OSError:
        return float("nan")


def pct(xs, q):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-t", type=float, default=0, help="seconds (0 = until the command ends / Ctrl-C)")
    ap.add_argument("-i", type=int, default=1000, help="interval ms (perf -I, >= 100)")
    ap.add_argument("-o", default=None)
    ap.add_argument("-l", default="rec")
    ap.add_argument("--mali", action="store_true")
    ap.add_argument("--chan", nargs=4, default=["arm", "gpu", "nna", "vpu_read1+vpu_read2"])
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not os.path.isdir(PMU):
        sys.exit("no meson_ddr_bw PMU")
    if int(open("/proc/sys/kernel/perf_event_paranoid").read()) > 0:
        sys.exit("perf_event_paranoid > 0: run root step 301 first")
    out = a.o or os.path.expanduser(f"~/alta-npu/runs/{time.strftime('%Y%m%d-%H%M%S')}-DDR-{a.l}")
    os.makedirs(out, exist_ok=True)

    names = ["total"] + list(a.chan)  # '+' joins ports inside one channel (kept: the CSV header is comma-separated)
    events = ["meson_ddr_bw/total_rw_bytes/"]
    for i, c in enumerate(a.chan):
        flt = ",".join(f"{p}=1" for p in c.split("+"))
        events.append(f"meson_ddr_bw/chan_{i + 1}_rw_bytes,{flt}/")
    perf = subprocess.Popen([PERF, "stat", "-a", "-x", ";", "-I", str(a.i), "-e", ",".join(events)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1)
    mali = None
    if a.mali:
        mali = subprocess.Popen([MALI_PROF, "-i", str(a.i), "-l", a.l, "-c", os.path.join(out, "mali.csv"),
                                 "-t", str(a.t if a.t > 0 else 36000)],
                                stdout=open(os.path.join(out, "mali_prof.log"), "w"), stderr=subprocess.STDOUT)
    child = subprocess.Popen(cmd) if cmd else None
    stop = [False]

    def on_sig(*_):
        stop[0] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    csvf = open(os.path.join(out, "ddr.csv"), "w")
    csvf.write("t_s," + ",".join(f"{n}_MBs" for n in names) + ",other_MBs,cpu_a53_pct,cpu_a73_pct,gpu_mhz,top\n")
    rows = []
    t0 = time.monotonic()
    ct, pt, tl = cpu_times(), proc_times(), time.monotonic()
    cur = {}
    os.set_blocking(perf.stderr.fileno(), True)
    while not stop[0]:
        line = perf.stderr.readline()
        if not line:
            break
        f = line.strip().split(";")
        if len(f) < 4 or not f[0].replace(".", "", 1).isdigit():
            if line.strip() and not line.startswith("#"):
                sys.stderr.write("perf: " + line)
            continue
        ts, val, unit, ev = float(f[0]), f[1], f[2], f[3]
        try:
            v = float(val)
        except ValueError:
            v = float("nan")
        # the PMU counts 16-byte units and scales them to MiB (scale 16 / 2^20); report decimal MB
        mb = v * 1.048576 if unit == "MB" else v / 1e6
        idx = next((k for k, e in enumerate(events) if e.strip("/").split("/")[-1].split(",")[0] in ev), None)
        if idx is None:
            continue
        cur[idx] = mb / (a.i / 1000.0)
        if len(cur) == len(events):
            now = time.monotonic()
            c2, p2 = cpu_times(), proc_times()
            load = cluster_load(ct, c2)
            top = top_procs(pt, p2, now - tl)
            ct, pt, tl = c2, p2, now
            vals = [cur[k] for k in range(len(events))]
            other = vals[0] - sum(vals[1:])
            r = {"t": ts, "v": vals, "other": other, "a53": load["a53"], "a73": load["a73"], "mhz": read_freq(),
                 "top": top}
            rows.append(r)
            csvf.write(f"{ts:.1f}," + ",".join(f"{x:.1f}" for x in vals) + f",{other:.1f},{r['a53']:.0f},"
                       f"{r['a73']:.0f},{r['mhz']:.0f}," + " ".join(f"{c}:{p}" for c, p in top) + "\n")
            csvf.flush()
            cur = {}
        if child is not None and child.poll() is not None:
            break
        if a.t > 0 and time.monotonic() - t0 >= a.t:
            break
    perf.send_signal(signal.SIGINT)
    try:
        perf.wait(5)
    except subprocess.TimeoutExpired:
        perf.kill()
    if mali is not None:
        mali.send_signal(signal.SIGINT)
        try:
            mali.wait(10)
        except subprocess.TimeoutExpired:
            mali.kill()
    if child is not None and child.poll() is None:
        child.terminate()
    csvf.close()

    lines = [f"ddr_rec {a.l}: {len(rows)} intervals of {a.i} ms, channels {names[1:]}, out {out}"]
    if rows:
        cols = names + ["other"]
        lines.append(f"{'MB/s':<24}{'median':>9}{'p90':>9}{'p99':>9}{'max':>9}{'mean':>9}")
        for k, n in enumerate(cols):
            xs = [r["v"][k] if k < len(names) else r["other"] for r in rows]
            lines.append(f"{n:<24}{pct(xs, .5):>9.0f}{pct(xs, .9):>9.0f}{pct(xs, .99):>9.0f}{max(xs):>9.0f}"
                         f"{statistics.fmean(xs):>9.0f}")
        for n in ("a53", "a73"):
            xs = [r[n] for r in rows]
            lines.append(f"cpu {n} % of cluster       {pct(xs, .5):>9.0f}{pct(xs, .9):>9.0f}{pct(xs, .99):>9.0f}"
                         f"{max(xs):>9.0f}{statistics.fmean(xs):>9.0f}")
        tops = {}
        for r in rows:
            for c, p in r["top"]:
                tops.setdefault(c, []).append(p)
        best = sorted(tops.items(), key=lambda kv: -sum(kv[1]))[:6]
        lines.append("busiest processes (mean % of one CPU over the intervals they were in the top 3): "
                     + ", ".join(f"{c} {statistics.fmean(v):.0f} ({len(v)})" for c, v in best))
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"RESULT ddr_rec label={a.l} intervals={len(rows)} dir={out}")
    if child is not None:
        sys.exit(child.returncode if child.returncode is not None else 0)


if __name__ == "__main__":
    main()
