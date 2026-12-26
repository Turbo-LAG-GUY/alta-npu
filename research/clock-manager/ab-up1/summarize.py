#!/usr/bin/env python3
"""summarize: turn an ab-run.sh results folder into markdown tables (2026-12-26).
  python3 summarize.py run-YYYYMMDD-HHMMSS > run-.../SUMMARY.md
"""
import glob
import json
import os
import re
import statistics
import sys

D = sys.argv[1]


def js(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def a73_share(wb):
    h = wb.get("cpu_hist", {})
    n = sum(h.values())
    return 100 * sum(v for k, v in h.items() if int(k) >= 2) / n if n else float("nan")


def cm_boost(p):
    """clock manager report: raised share of time per cluster, prediction hits."""
    try:
        t = open(p).read()
    except OSError:
        return ""
    r = re.findall(r"cluster (A53|A73): (\d+) clock writes, raised ([\d.]+) ms in all \(([\d.]+)% of the time\)", t)
    return ", ".join(f"{c} raised {pct}%" for c, _, _, pct in r)


def cm_targets(p):
    out = {}
    try:
        for line in open(p):
            m = re.match(r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)us\s+(\d+)us", line)
            if m:
                out[m.group(1)] = (int(m.group(3)), int(m.group(4)) / 1000, int(m.group(5)) / 1000)
    except OSError:
        pass
    return out


def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


print(f"# alta-up1 comparisons: {os.path.basename(D.rstrip('/'))}\n")
print("Wake test = wakebench.py, 100 wakes every 500 ms (tray-script-like refresh). Energy = the kernel energy model's "
      "estimate (dynamic power only, coefficients borrowed from hi3660), not watts. Two runs per setup, ABBA order.\n")

# ---- U ----
rows = {}
for p in sorted(glob.glob(f"{D}/U*-*.wb.json")):
    label = os.path.basename(p)[:-8]
    cond = label.split("-", 1)[1]
    wb, em = js(p), js(p.replace(".wb.json", ".em.json"))
    rows.setdefault(cond, []).append((wb, em, cm_boost(p.replace(".wb.json", ".cm.txt"))))
if rows:
    print("## U. uclamp vs the clock manager\n")
    print("| setup | median ms | p90 ms | mean ms | on A73 | model energy J (55 s) | clock changes/s A53 / A73 | manager |")
    print("|---|---|---|---|---|---|---|---|")
    for cond in ("plain", "mgr", "uclamp", "both"):
        rs = rows.get(cond, [])
        if not rs:
            continue
        f = lambda k: avg([r[0][k] / 1000 for r in rs if r[0]])
        e = avg([r[1]["model_total_J"] for r in rs if r[1]])
        c53 = avg([r[1]["clock_changes_per_s"]["A53"] for r in rs if r[1]])
        c73 = avg([r[1]["clock_changes_per_s"]["A73"] for r in rs if r[1]])
        sh = avg([a73_share(r[0]) for r in rs if r[0]])
        mg = "; ".join(r[2] for r in rs if r[2])
        print(f"| {cond} | {f('median_us'):.2f} | {f('p90_us'):.2f} | {f('mean_us'):.2f} | {sh:.0f}% | {e:.1f} | "
              f"{c53:.0f} / {c73:.0f} | {mg} |")
    print()

# ---- E ----
erows = {}
for p in sorted(glob.glob(f"{D}/E*-eas*-idle.em.json")):
    b = os.path.basename(p)
    v = re.search(r"eas(\d)", b).group(1)
    pre = p[: -len("-idle.em.json")]
    erows.setdefault(v, []).append((js(p), js(pre + "-wb.wb.json"), js(pre + "-wb.em.json"), cm_targets(pre + ".cm.txt")))
if erows:
    print("## E. energy-aware scheduling off (0) vs on (1)\n")
    print("Normal desktop, 150 s per phase, clock manager in observe mode (no boosts) timing the tray apps.\n")
    print("| EAS | model avg mW (desktop) | busy CPU-s A53 / A73 | mean clock A53 / A73 MHz | clock changes/s A53 / A73 | "
          "wake test median / p90 ms | wake test on A73 |")
    print("|---|---|---|---|---|---|---|")
    for v in ("0", "1"):
        rs = erows.get(v, [])
        if not rs:
            continue
        g = lambda k, c=None: avg([(r[0][k][c] if c else r[0][k]) for r in rs if r[0]])
        wm = avg([r[1]["median_us"] / 1000 for r in rs if r[1]])
        wp = avg([r[1]["p90_us"] / 1000 for r in rs if r[1]])
        sh = avg([a73_share(r[1]) for r in rs if r[1]])
        print(f"| {v} | {g('model_avg_mW'):.0f} | {g('busy_cpu_s', 'A53'):.1f} / {g('busy_cpu_s', 'A73'):.1f} | "
              f"{g('mean_clock_mhz', 'A53'):.0f} / {g('mean_clock_mhz', 'A73'):.0f} | "
              f"{g('clock_changes_per_s', 'A53'):.0f} / {g('clock_changes_per_s', 'A73'):.0f} | {wm:.2f} / {wp:.2f} | {sh:.0f}% |")
    print()
    print("Tray apps per wake (observe mode, median wall time in ms, average of the two phases):\n")
    names = sorted({n for v in erows for r in erows[v] for n in r[3]})
    print("| app | EAS 0 | EAS 1 |")
    print("|---|---|---|")
    for n in names:
        cells = [f"{avg([r[3][n][2] for r in erows.get(v, []) if n in r[3]]):.1f}" for v in ("0", "1")]
        print(f"| {n} | {cells[0]} | {cells[1]} |")
    print()

# ---- S ----
srows = []
for v in ("100", "20", "5"):
    row = {"v": v}
    for cl in ("a73", "a53"):
        p = f"{D}/S-settle{v}-{cl}.tsv"
        if not os.path.exists(p):
            continue
        meds = []
        for line in open(p).read().splitlines()[1:]:
            f = line.split("\t")
            n, med = int(f[3]), int(f[4])
            if n > 0:
                meds += [med] * n
        row[cl] = (statistics.median(meds) / 1000, len(meds)) if meds else None
    row["soak"] = js(f"{D}/S-settle{v}-soak.json")
    if len(row) > 2 or row["soak"]:
        srows.append(row)
if srows:
    print("## S. clock settle wait (g12a.cpu_clk_settle_us)\n")
    print("Cost of one forced clock change (clkcost, sample-weighted median of the per-transition medians):\n")
    print("| settle us | A73 ms per change (samples) | A53 ms per change (samples) | soak |")
    print("|---|---|---|---|")
    for r in srows:
        c = lambda k: f"{r[k][0]:.2f} ({r[k][1]})" if r.get(k) else "-"
        s = r["soak"]
        st = "-" if not s else (f"{'PASS' if s['pass'] else 'FAIL'}: {s['secs']} s, {s['clock_changes']['A53']} + "
                                f"{s['clock_changes']['A73']} clock changes, {s['raises_that_changed_clock']} loaded raises, "
                                f"{s['checks_ok']} checks, {s['checks_bad']} wrong, {len(s['kernel_errors'])} kernel errors")
        print(f"| {r['v']} | {c('a73')} | {c('a53')} | {st} |")
    print()
log = f"{D}/run.log"
if os.path.exists(log):
    print("## Run log (tail)\n\n```")
    print("\n".join(open(log).read().splitlines()[-6:]))
    print("```")
