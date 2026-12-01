#!/usr/bin/env python3
"""memwatch - companion to memwatchd, the Alta's swap-thrash predictor (README.md in this folder).

  memwatch.py status [--json]        what the daemon sees now; exit 0 ok, 1 watch, 2 danger, 3 thrashing, 4 no daemon
  memwatch.py preflight --need-mb N [--pinned]
                                     before starting something big: will N MB more push the board into swap?
                                     --pinned: the memory is NPU/GPU buffers (they can't use the CMA pool's free part)
                                     exit 0 fits, 1 tight (some of it goes to swap), 2 not now (danger/thrashing)
  memwatch.py bootstrap              fit the starting model from the npu-observe history (MemAvailable only)
  memwatch.py train [--force]        refit on memwatchd's own data (all 13 features) once it has thrash events;
                                     installs the new model only if it beats the current one on held-out boots
  memwatch.py report                 how much data there is, how many thrash events, how the current model does
"""
import argparse, glob, json, math, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DAEMON = os.path.join(HERE, "bin", "memwatchd")
MODEL = os.environ.get("MEMWATCH_MODEL", os.path.join(HERE, "model.txt"))
STATE = os.environ.get("MEMWATCH_STATE", os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid()), "memwatch"))
DATA = os.environ.get("MEMWATCH_DATA", os.path.expanduser("~/Documents/AI_Projects/memwatch-data"))
KIT = os.path.expanduser("~/alta-npu")
VENV_PY = os.path.expanduser("~/Documents/AI_Projects/.venv/bin/python")
LEVELS = ["ok", "watch", "danger", "thrashing"]
HORIZON = 60          # predict a thrash starting within this many seconds
RESERVE_MB = 300      # left free for the desktop in preflight


def need_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        if os.path.exists(VENV_PY) and os.path.realpath(sys.executable) != os.path.realpath(VENV_PY):
            os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
        sys.exit("memwatch: numpy is needed for this command")


def uptime():
    with open("/proc/uptime") as f:
        return float(f.read().split()[0])


def read_state():
    try:
        with open(os.path.join(STATE, "state.json")) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return None
    st["age_s"] = uptime() - st.get("up", 0)
    return st


def read_model(path=MODEL):
    m = {"name": "none", "bias": -20.0, "w": {}, "watch": 0.3, "danger": 0.7}
    try:
        for line in open(path):
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            if p[0] == "name":
                m["name"] = " ".join(p[1:])
            elif p[0] == "w" and len(p) == 3:
                m["w"][p[1]] = float(p[2])
            elif p[0] in ("bias", "watch", "danger") and len(p) == 2:
                m[p[0]] = float(p[1])
    except OSError:
        pass
    return m


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


# ---------------------------------------------------------------- status / preflight
def cmd_status(a):
    st = read_state()
    if not st or st["age_s"] > 10:
        print("memwatch: daemon not running (no fresh %s/state.json); start it: systemctl --user start alta-memwatch" % STATE)
        return 4
    if a.json:
        print(json.dumps(st, indent=1))
        return LEVELS.index(st["level"])
    print("level %-9s risk %.2f (watch >= %.2f, danger >= %.2f; model %s)" % (st["level"], st["risk"], st["watch"], st["danger"], st["model"]))
    print("memory: %d MB available, %d MB of it outside the CMA pool (what NPU/GPU buffers and the kernel can use)"
          % (st["memavail_mb"], st["avail_nocma_mb"]))
    print("swap: %d MB free, swap-in %d pages/s; major faults %d/s; %.1f tasks waiting on I/O; starting a program takes %d ms"
          % (st["swapfree_mb"], st["swapin_pages_s"], st["majflt_s"], st["blocked"], st["probe_ms"]))
    if st["level"] != "ok":
        print("in this level for %d s" % (st["up"] - st["level_since_up"]))
    return LEVELS.index(st["level"])


def cmd_preflight(a):
    st = read_state()
    if not st or st["age_s"] > 10:
        print("memwatch: daemon not running, can't check; start it: systemctl --user start alta-memwatch")
        return 1
    m = read_model()
    have = st["avail_nocma_mb"] if a.pinned else st["memavail_mb"]
    left = have - a.need_mb - RESERVE_MB
    # what the model says once the job's memory is gone (only the availability term changes)
    z = logit(st["risk"]) + m["w"].get("avail_nc", 0.0) * (-a.need_mb / max(st["memtotal_mb"], 1))
    after = 1 / (1 + math.exp(-z))
    kind = "pinned (NPU/GPU buffers)" if a.pinned else "ordinary"
    print("need %d MB %s; available for it %d MB (keeping %d MB for the desktop)" % (a.need_mb, kind, have - RESERVE_MB, RESERVE_MB))
    print("risk now %.2f (%s), predicted after it starts %.2f (danger >= %.2f)" % (st["risk"], st["level"], after, m["danger"]))
    if st["level"] in ("danger", "thrashing"):
        print("NOT NOW: the board is already at '%s'" % st["level"])
        return 2
    if left < 0 or after >= m["danger"]:
        print("TIGHT: about %d MB would have to go to swap first; close something (browser, other sessions) or expect slowness"
              % max(-left, 0))
        return 1
    print("FITS: %d MB to spare" % left)
    return 0


# ---------------------------------------------------------------- shared fitting / evaluation
def fit_logistic(X, y, l2=1e-3, iters=3000, lr=0.5):
    import numpy as np
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    pos = y.sum()
    sw = np.where(y > 0, (len(y) - pos) / max(pos, 1), 1.0); sw /= sw.mean()   # balanced classes
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        w -= lr * (Z.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w / sd, b - (w / sd) @ mu


def auc(s, y):
    import numpy as np
    P = y.sum(); N = len(y) - P
    if not P or not N:
        return float("nan")
    r = np.empty(len(s)); r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return (r[y > 0].sum() - P * (P + 1) / 2) / (P * N)


def next_after(starts, t):
    """for each time in t, the first start time after it (inf if none)"""
    import numpy as np
    if len(starts) == 0:
        return np.full(len(t), np.inf)
    nxt = np.searchsorted(starts, t, side="right")
    return np.where(nxt < len(starts), starts[np.minimum(nxt, len(starts) - 1)], np.inf)


def sigmoid(z):
    import numpy as np
    return 1 / (1 + np.exp(-z))


def write_model(name, bias, weights, watch, danger, comments):
    if os.path.exists(MODEL):
        os.replace(MODEL, MODEL + "." + time.strftime("%Y%m%d-%H%M%S"))
    with open(MODEL + ".tmp", "w") as f:
        f.write("# memwatch model v1 - written by memwatch.py on %s\n" % time.strftime("%F %T"))
        for c in comments:
            f.write("# %s\n" % c)
        f.write("name %s\nbias %.6f\n" % (name, bias))
        for k, v in weights.items():
            f.write("w %s %.6f\n" % (k, v))
        f.write("watch %.3f\ndanger %.3f\n" % (watch, danger))
    os.replace(MODEL + ".tmp", MODEL)
    print("wrote %s (%s); memwatchd picks it up within 10 s" % (MODEL, name))


# ---------------------------------------------------------------- bootstrap from npu-observe history
def load_observe():
    """1-second npu-observe captures: uptime, MemAvailable, CmaFree. A gap of > 8 s between samples = the
    observer was starved = a stall (it got 117 of 780 samples during the 2026-11-23 swap stall)."""
    import numpy as np
    caps = []
    files = sorted(glob.glob(KIT + "/runs/*-capture/observe.txt"))
    pat = re.compile(r"up=([\d.]+).*?cma_free_kb=(\d+) memavail_mb=(\d+)")
    for f in files:
        with open(f, errors="replace") as fh:
            head = fh.readline()
            if "interval=1s" not in head:
                continue
            t, a = [], []
            for line in fh:
                m = pat.search(line)
                if m:
                    t.append(float(m.group(1))); a.append(int(m.group(3)) - int(m.group(2)) / 1024)
        if len(t) >= 20:
            caps.append((os.path.basename(os.path.dirname(f))[:8], np.array(t), np.array(a)))
    return caps


def cmd_bootstrap(a):
    need_numpy()
    import numpy as np
    mt = int(open("/proc/meminfo").readline().split()[1]) / 1024
    caps = load_observe()
    X, Y, G, C, T = [], [], [], [], []
    stall_at = {}
    for ci, (day, t, av) in enumerate(caps):
        gaps = np.diff(t); gs = t[:-1][gaps > 8]
        if len(gs):
            stall_at[ci] = gs[0]
        later = next_after(gs, t)                              # first stall start after each sample
        X.append(av / mt); Y.append((later - t <= HORIZON).astype(float))
        G += [day] * len(t); C += [ci] * len(t); T.append(t)
    X = np.concatenate(X)[:, None]; Y = np.concatenate(Y); G = np.array(G); C = np.array(C); T = np.concatenate(T)
    print("npu-observe history: %d one-second captures, %d samples, %d stalled captures, %d samples within %d s of a stall"
          % (len(caps), len(Y), len(stall_at), int(Y.sum()), HORIZON))
    cv = np.zeros(len(Y))
    for d in sorted(set(G)):
        tr = G != d
        if Y[tr].sum() == 0:
            continue
        w, b = fit_logistic(X[tr], Y[tr]); cv[G == d] = sigmoid(X[G == d] @ w + b)
    print("leave-one-day-out AUC %.3f" % auc(cv, Y))
    rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        warned, leads, fa = 0, [], 0
        for ci in range(len(caps)):
            m = C == ci; al = T[m][cv[m] >= thr]
            if ci in stall_at:
                pre = al[(al < stall_at[ci]) & (al >= stall_at[ci] - 600)]
                if len(pre):
                    warned += 1; leads.append(stall_at[ci] - pre[0])
            elif len(al):
                fa += 1
        rows.append((thr, warned, float(np.median(leads)) if leads else 0.0, fa / max(len(caps) - len(stall_at), 1)))
        print("  threshold %.2f: warned before %d/%d stalls, median warning %4.0f s, false alarm in %4.1f%% of calm runs"
              % (thr, warned, len(stall_at), rows[-1][2], 100 * rows[-1][3]))
    w, b = fit_logistic(X, Y)
    watch = min((r[0] for r in rows if r[3] <= 0.15), default=0.5)
    danger = min((r[0] for r in rows if r[3] <= 0.07), default=0.85)
    mb = lambda p: (logit(p) - b) / w[0] * mt
    print("model: risk rises as memory outside the CMA pool falls; watch below ~%d MB, danger below ~%d MB" % (mb(watch), mb(danger)))
    dr = [r for r in rows if r[0] == danger][0]
    write_model("bootstrap-observe-%s" % time.strftime("%Y%m%d"), b, {"avail_nc": w[0]}, watch, danger, [
        "starting model: MemAvailable minus CmaFree only (the npu-observe history has nothing else), fit on %d"
        " one-second captures (%d stalled, from the NPU/LLM runs)" % (len(caps), len(stall_at)),
        "leave-one-day-out AUC %.3f; at danger %.2f: warned before %d/%d stalls, median %d s ahead, false alarm in"
        " %.1f%% of calm runs" % (auc(cv, Y), danger, dr[1], len(stall_at), dr[2], 100 * dr[3]),
        "replace with: memwatch.py train (uses memwatchd's swap-in, refault, I/O-wait and probe features)"])
    return 0


# ---------------------------------------------------------------- training on memwatchd data
def replay(path, model):
    import numpy as np
    out = subprocess.run([DAEMON, "--replay", path, "--model", model], capture_output=True, text=True, check=True).stdout
    lines = out.strip().split("\n")
    head = lines[0].split(",")
    arr = np.array([[float(x) for x in l.split(",")] for l in lines[1:]]) if len(lines) > 1 else np.zeros((0, len(head)))
    return head, arr


def events_of(t, th):
    """thrash events: thrash_now on for >= 5 of 10 consecutive samples; returns start times"""
    import numpy as np
    starts, i, n = [], 0, len(th)
    while i < n:
        if th[i] and th[i:i + 10].sum() >= 5:
            starts.append(t[i])
            j = i
            while j < n and th[max(j - 9, 0):j + 1].sum() > 0:      # skip to the end of the episode
                j += 1
            i = j
        else:
            i += 1
    return np.array(starts)


SHUTDOWN_S = 120


def stop_marker(path):
    """uptime of the daemon's clean-exit marker ('# stop up=...'), inf if the file has none (crash, reset, running)"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(f.tell() - 4096, 0))
            tail = f.read().decode(errors="replace")
    except OSError:
        return float("inf")
    m = re.findall(r"# stop up=([\d.]+)", tail)
    return float(m[-1]) if m else float("inf")


def load_data(model):
    import numpy as np
    sets = []
    for f in sorted(glob.glob(os.path.join(DATA, "memwatch-*.csv"))):
        head, arr = replay(f, model)
        if len(arr) < 120:
            continue
        t = arr[:, 0]; th = arr[:, head.index("thrash_now")]
        stop = stop_marker(f)
        quiet = t >= stop - SHUTDOWN_S                          # logout/shutdown churn: not a thrash, not calm either
        ev = events_of(t, np.where(quiet, 0, th))
        later = next_after(ev, t)
        y = (later - t <= HORIZON).astype(float)
        keep = (th == 0) & ~quiet                               # predict, don't just detect
        sets.append(dict(file=os.path.basename(f), head=head, X=arr[:, 1:1 + 13], y=y, t=t, th=th, ev=ev,
                         risk=arr[:, head.index("risk")], keep=keep))
    return sets


def event_eval(sets, scores, thr):
    import numpy as np
    warned = total = 0; leads = []; fa = 0; hours = 0.0
    for s, p in zip(sets, scores):
        t = s["t"]; al = t[(p >= thr) & s["keep"]]
        hours += (t[-1] - t[0]) / 3600
        for e in s["ev"]:
            total += 1
            pre = al[(al < e) & (al >= e - 600)]
            if len(pre):
                warned += 1; leads.append(e - pre[0])
        # false alarm episodes: alarm starts (gap > 60 s from the previous alarm) with no event in the next 180 s
        if len(al):
            st = al[np.concatenate([[True], np.diff(al) > 60])]
            for a0 in st:
                if not np.any((s["ev"] >= a0) & (s["ev"] <= a0 + 180)):
                    fa += 1
    return warned, total, (float(np.median(leads)) if leads else 0.0), fa / max(hours, 1e-9)


def cmd_train(a):
    need_numpy()
    import numpy as np
    sets = load_data(MODEL)
    if not sets:
        print("memwatch: no data yet in %s (memwatchd writes it; give it a few hours)" % DATA)
        return 1
    names = sets[0]["head"][1:14]
    nev = sum(len(s["ev"]) for s in sets); hours = sum((s["t"][-1] - s["t"][0]) / 3600 for s in sets)
    files_ev = sum(1 for s in sets if len(s["ev"]))
    print("data: %d files, %.1f h, %d thrash events in %d files" % (len(sets), hours, nev, files_ev))
    if (nev < 3 or files_ev < 2) and not a.force:
        print("not enough thrash events to train yet (need 3 in 2+ files); keep collecting. Current model stays: %s" % read_model()["name"])
        return 0
    X = np.concatenate([s["X"][s["keep"]] for s in sets]); Y = np.concatenate([s["y"][s["keep"]] for s in sets])
    grp = np.concatenate([[i] * int(s["keep"].sum()) for i, s in enumerate(sets)])
    cv = np.zeros(len(Y))
    for g in sorted(set(grp)):
        tr = grp != g
        if Y[tr].sum() == 0:
            continue
        w, b = fit_logistic(X[tr], Y[tr]); cv[grp == g] = sigmoid(X[grp == g] @ w + b)
    cur = np.concatenate([s["risk"][s["keep"]] for s in sets])
    a_new, a_cur = auc(cv, Y), auc(cur, Y)
    print("held-out AUC: new %.3f vs current model %.3f" % (a_new, a_cur))
    # full per-file score arrays for the event evaluation (thrash rows get the score too, but are not counted)
    cv_sets, pos = [], 0
    for s in sets:
        p = np.zeros(len(s["t"])); k = int(s["keep"].sum()); p[s["keep"]] = cv[pos:pos + k]; pos += k; cv_sets.append(p)
    best = None
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        wn, tot, lead, fah = event_eval(sets, cv_sets, thr)
        wc, _, leadc, fahc = event_eval(sets, [s["risk"] for s in sets], thr)
        print("  threshold %.2f: new warned %d/%d (median %3.0f s, %.2f false alarms/h) | current %d/%d (%3.0f s, %.2f/h)"
              % (thr, wn, tot, lead, fah, wc, tot, leadc, fahc))
        if fah <= 0.1 and (best is None or wn > best[1]):
            best = (thr, wn, lead, fah)
    if not (a_new > a_cur or a.force):
        print("the new model is not better on held-out boots; keeping %s" % read_model()["name"])
        return 0
    w, b = fit_logistic(X, Y)
    danger = best[0] if best else 0.85
    watch = max(0.3, round(danger - 0.3, 2))
    write_model("trained-%s" % time.strftime("%Y%m%d"), b, dict(zip(names, w)), watch, danger, [
        "trained on %d memwatchd files, %.1f h, %d thrash events; held-out AUC %.3f (previous model %.3f)" % (len(sets), hours, nev, a_new, a_cur),
        "danger %.2f: warned %s/%d events, median %.0f s ahead, %.2f false alarms per hour (held-out)"
        % (danger, best[1] if best else "?", nev, best[2] if best else 0, best[3] if best else 0)])
    return 0


def cmd_report(a):
    need_numpy()
    sets = load_data(MODEL)
    m = read_model()
    hours = sum((s["t"][-1] - s["t"][0]) / 3600 for s in sets)
    nev = sum(len(s["ev"]) for s in sets)
    print("model %s (watch %.2f, danger %.2f)" % (m["name"], m["watch"], m["danger"]))
    print("data %s: %d files, %.1f h, %d thrash events" % (DATA, len(sets), hours, nev))
    for s in sets:
        if len(s["ev"]):
            print("  %s: events at uptime %s" % (s["file"], ", ".join("%.0f" % e for e in s["ev"])))
    if sets:
        wd, tot, lead, fah = event_eval(sets, [s["risk"] for s in sets], m["danger"])
        print("current model at danger: warned %d/%d events, median %.0f s ahead, %.2f false alarms per hour" % (wd, tot, lead, fah))
    ev_log = os.path.join(DATA, "events.log")
    if os.path.exists(ev_log):
        print("last level changes (events.log):")
        for line in open(ev_log).readlines()[-8:]:
            print("  " + line.rstrip())
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status"); p.add_argument("--json", action="store_true"); p.set_defaults(f=cmd_status)
    p = sub.add_parser("preflight"); p.add_argument("--need-mb", type=float, required=True)
    p.add_argument("--pinned", action="store_true"); p.set_defaults(f=cmd_preflight)
    p = sub.add_parser("bootstrap"); p.set_defaults(f=cmd_bootstrap)
    p = sub.add_parser("train"); p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_train)
    p = sub.add_parser("report"); p.set_defaults(f=cmd_report)
    a = ap.parse_args()
    sys.exit(a.f(a))


if __name__ == "__main__":
    main()
