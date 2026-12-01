#!/usr/bin/python3
"""sram-status: a monitor for the A311D's 1 MiB AXI SRAM (physical 0xff000000), shared by NPU programs and the
CPU / Mali GPU through the alta_sram module (~/alta-npu/research/axi-sram-cpu).

    sram_status.py              top-bar indicator; its menu opens the monitor window
    sram_status.py --window     the monitor window alone
    sram_status.py --watch      live view in the terminal
    sram_status.py --once       one report (add --json for JSON)
    sram_status.py --install    start the indicator at login + "AXI SRAM Monitor" in the app menu (--uninstall)

What it shows, and where it comes from (read only: it never opens /dev/alta-sram or the NPU):

    split, map       /sys/class/misc/alta-sram/clients (module v4): every NPU reservation (from offset 0) and every
                     CPU/GPU allocation (from the top down) with its process, offset and size; drawn as the 1 MiB in
                     256 granules of 4 KiB. Module v3 has no listing: totals only.
    floor            npu_kib: the bottom part only NPU programs use. An NPU program whose plan fits in it holds no
                     reservation, so it shows as "NPU (floor)" in the process list, not on the map.
    totals           /sys/module/alta_sram/parameters (npu_reserved_kib, pool_used_kib, pool_allocs, npu_claims...).
    NPU programs     /proc/<pid>/fd links to the NPU's render node (found by path, node numbers swap between boots);
                     ETNA_ML_AXI_SRAM from /proc/<pid>/environ; the Teflon build from /proc/<pid>/maps, classified by
                     the messages compiled into it: "automatic split" (reserves what its plan needs), "claim" (the whole
                     SRAM or the floor), "ignores the split" (older alta builds: may overwrite CPU/GPU allocations).
                     Without root only your own processes are visible.
    NPU activity     the NPU's line in /proc/interrupts (it raises one as it finishes work).
    history, events  kept in memory while the indicator runs (10 minutes; the last 300 changes).
"""

import argparse
import colorsys
import json
import math
import mmap
import os
import re
import sys
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field

APP_ID = "org.altanpu.SramStatus"
ROOT = "/"                       # tests point this at a fake /sys + /proc + /dev (--root)
SRAM_PHYS = 0xFF000000
SRAM_KIB = 1024
GRAN_KIB = 4
NGRAN = SRAM_KIB // GRAN_KIB
HISTORY_S = 600
NPU_IRQ_NAME = "ff100000.npu"
MP = "/sys/module/alta_sram/parameters"
CLIENTS = "/sys/class/misc/alta-sram/clients"

# Colours that read on light and dark themes.
# Same palette as the NPU / GPU indicators (GNOME green #33d17a, orange #ffa348); CPU/GPU = GNOME yellow #f6d32d.
C_NPU = (0.20, 0.82, 0.48)       # NPU reservation
C_FLOOR = (0.20, 0.82, 0.48)     # the floor, hatched when nobody reserved it
C_POOL = (0.96, 0.83, 0.18)      # all CPU/GPU allocations together (history, icon)
C_FREE = (0.5, 0.5, 0.5)
C_WARN = (0.93, 0.55, 0.15)
POOL_HUES = [0.14, 0.08, 0.58, 0.95, 0.75, 0.0, 0.85, 0.55]   # amber, orange, blue, rose, purple, red, magenta, sky (no greens: green = NPU)


def host(path):
    return os.path.join(ROOT, path.lstrip("/")) if ROOT != "/" else path


def read(path, default=None):
    try:
        with open(host(path)) as f:
            return f.read()
    except OSError:
        return default


def read_int(path, default=None):
    v = read(path)
    try:
        return int(v.strip()) if v is not None else default
    except ValueError:
        return default


def kib(n):
    return f"{n:,} KiB" if n < 1024 or n % 1024 else f"{n // 1024} MiB"


def pool_colour(pid):
    h = POOL_HUES[zlib.crc32(str(pid).encode()) % len(POOL_HUES)]
    return colorsys.hls_to_rgb(h, 0.5, 0.62)


# --------------------------------------------------------------------------- data


@dataclass
class Client:
    kind: str            # "npu" (reservation from 0) or "pool" (CPU/GPU allocation)
    pid: int
    comm: str
    offset_kib: int
    size_kib: int
    flags: str           # reserve | claim | wc | cached
    name: str = ""       # friendlier process name (script for python)
    alive: bool = True


@dataclass
class NpuProc:
    pid: int
    comm: str
    name: str
    axi_env: str         # ETNA_ML_AXI_SRAM as started ("" = unset)
    axi_on: bool
    teflon: str          # path of the mapped libteflon, "" if none
    teflon_kind: str     # auto | claim | ignores | none | unknown | ""
    teflon_id: str       # sha256 prefix, or the file name


@dataclass
class Snapshot:
    t: float
    wall: float
    module: str                  # "" (not loaded) | v1 | v2 | v3 | v4
    floor_kib: int = 0
    npu_reserved_kib: int = 0
    npu_reservations: int = 0
    npu_claims: int = 0
    pool_used_kib: int = 0
    pool_allocs: int = 0
    proc_max_kib: int = 0
    allow_cached: bool = False
    etnaviv_axi: object = None   # True / False / None (no such parameter)
    clients: list = field(default_factory=list)
    npu_procs: list = field(default_factory=list)
    irq_total: object = None
    irq_rate: float = 0.0
    warnings: list = field(default_factory=list)

    @property
    def held_kib(self):
        return min(SRAM_KIB, self.npu_reserved_kib + self.pool_used_kib)

    @property
    def npu_side_kib(self):
        """What the NPU side has right now: its reservations, at least the floor."""
        if not self.module:
            return SRAM_KIB if self.etnaviv_axi else 0
        return max(self.floor_kib, self.npu_reserved_kib)

    @property
    def free_kib(self):
        if not self.module:
            return 0
        return max(0, SRAM_KIB - self.npu_side_kib - self.pool_used_kib)


def proc_name(pid, comm):
    raw = read(f"/proc/{pid}/cmdline")
    if not raw:
        return comm
    args = [a for a in raw.split("\0") if a]
    if comm.startswith("python") or (args and os.path.basename(args[0]).startswith("python")):
        for a in args[1:]:
            if a.endswith(".py"):
                return f"{comm} {os.path.basename(a)}"
    return comm


def parse_clients(text):
    header, out = {}, []
    for line in (text or "").splitlines():
        if line.startswith("# npu_floor_kib="):
            for kv in line[2:].split():
                k, _, v = kv.partition("=")
                try:
                    header[k] = int(v)
                except ValueError:
                    pass
            continue
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 6 or p[0] not in ("npu", "pool"):
            continue
        try:
            out.append(Client(p[0], int(p[1]), " ".join(p[2:-3]), int(p[-3]), int(p[-2]), p[-1]))
        except ValueError:
            continue
    return header, out


_teflon_cache = {}


def teflon_info(path):
    """(kind, id) for a mapped libteflon: classified by the messages compiled into it."""
    real = host(path)
    try:
        st = os.stat(real)
    except OSError:
        return "unknown", os.path.basename(path)
    key = (path, st.st_ino, st.st_mtime_ns)
    if key in _teflon_cache:
        return _teflon_cache[key]
    kind, ident = "unknown", os.path.basename(path)
    m = re.search(r"\.so\.([0-9a-f]{8})", path)
    if m:
        ident = m.group(1)
    try:
        with open(real, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            if mm.find(b"automatic split") >= 0:
                kind = "auto"
            elif mm.find(b"alta_sram loaded") >= 0:
                kind = "claim"
            elif mm.find(b"AXI SRAM: placed") >= 0:
                kind = "ignores"
            else:
                kind = "none"
    except (OSError, ValueError):
        pass
    _teflon_cache[key] = (kind, ident)
    return kind, ident


TEFLON_KIND_TEXT = {
    "auto": "automatic split",
    "claim": "claim (all or the floor)",
    "ignores": "IGNORES the split",
    "none": "no AXI SRAM code",
    "unknown": "unknown build",
    "": "-",
}


def npu_render_node():
    """The NPU's DRM render node as a /dev path (numbers swap between boots)."""
    link = "/dev/dri/by-path/platform-etnaviv-render"
    try:
        target = os.readlink(host(link))
        return os.path.normpath(os.path.join(os.path.dirname(link), target))
    except OSError:
        pass
    try:
        for n in sorted(os.listdir(host("/sys/class/drm"))):
            if n.startswith("renderD"):
                drv = os.readlink(host(f"/sys/class/drm/{n}/device/driver"))
                if os.path.basename(drv) == "etnaviv":
                    return f"/dev/dri/{n}"
    except OSError:
        pass
    return None


def axi_env_on(v):
    if v is None or v == "":
        return False
    if v == "all":
        return True
    try:
        return int(v) > 0
    except ValueError:
        return False


def npu_processes(node):
    out = []
    if not node:
        return out
    try:
        pids = [p for p in os.listdir(host("/proc")) if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        fd_dir = host(f"/proc/{pid}/fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        hit = False
        for fd in fds:
            try:
                if os.readlink(os.path.join(fd_dir, fd)) == node:
                    hit = True
                    break
            except OSError:
                continue
        if not hit:
            continue
        comm = (read(f"/proc/{pid}/comm") or "?").strip()
        env = read(f"/proc/{pid}/environ") or ""
        axi = ""
        for kv in env.split("\0"):
            if kv.startswith("ETNA_ML_AXI_SRAM="):
                axi = kv.split("=", 1)[1]
        teflon = ""
        for line in (read(f"/proc/{pid}/maps") or "").splitlines():
            if "libteflon" in line:
                teflon = line.split(None, 5)[-1].strip()
                break
        kind, ident = ("", "")
        if teflon:
            if teflon.endswith("(deleted)"):
                kind, ident = "unknown", os.path.basename(teflon.replace(" (deleted)", "")) + " (replaced on disk)"
            else:
                kind, ident = teflon_info(teflon)
        out.append(NpuProc(int(pid), comm, proc_name(pid, comm), axi, axi_env_on(axi), teflon, kind, ident))
    return sorted(out, key=lambda p: p.pid)


def npu_irq_total():
    txt = read("/proc/interrupts")
    if not txt:
        return None
    for line in txt.splitlines():
        if NPU_IRQ_NAME in line:
            total = 0
            for tok in line.split(":", 1)[1].split():
                if tok.isdigit():
                    total += int(tok)
                else:
                    break
            return total
    return None


def module_version(params):
    if "npu_reserved_kib" in params:
        return "v4"
    if "npu_claims" in params:
        return "v3"
    if "pool_used_kib" in params:
        return "v2"
    return "v1"


def take_snapshot(prev=None):
    now = time.monotonic()
    s = Snapshot(t=now, wall=time.time(), module="")
    try:
        params = set(os.listdir(host(MP)))
    except OSError:
        params = None
    if params is not None:
        s.module = module_version(params)
        g = lambda n, d=0: read_int(f"{MP}/{n}", d)
        s.floor_kib = g("npu_kib")
        s.npu_reserved_kib = g("npu_reserved_kib")
        s.npu_reservations = g("npu_reservations")
        s.npu_claims = g("npu_claims")
        s.pool_used_kib = g("pool_used_kib")
        s.pool_allocs = g("pool_allocs")
        s.proc_max_kib = g("proc_max_kib")
        s.allow_cached = (read(f"{MP}/allow_cached") or "N").strip() in ("Y", "1")
        if s.module == "v3" and s.npu_claims:
            s.npu_reserved_kib = SRAM_KIB
        _, s.clients = parse_clients(read(CLIENTS))
        for c in s.clients:
            c.alive = os.path.isdir(host(f"/proc/{c.pid}"))
            c.name = proc_name(c.pid, c.comm) if c.alive else c.comm
    ax = read("/sys/module/etnaviv/parameters/axi_sram")
    s.etnaviv_axi = None if ax is None else ax.strip() in ("Y", "1")
    s.npu_procs = npu_processes(npu_render_node())
    s.irq_total = npu_irq_total()
    if prev is not None and prev.irq_total is not None and s.irq_total is not None and s.t > prev.t:
        s.irq_rate = max(0, s.irq_total - prev.irq_total) / (s.t - prev.t)
    s.warnings = warnings_for(s)
    return s


def warnings_for(s):
    w = []
    if s.module:
        for p in s.npu_procs:
            if p.axi_on and p.teflon_kind == "ignores":
                msg = (f"{p.name} (pid {p.pid}) runs a Teflon build that ignores the split "
                       f"({p.teflon_id}) with ETNA_ML_AXI_SRAM={p.axi_env}")
                w.append(msg + (": it can overwrite CPU/GPU allocations now in use" if s.pool_used_kib else
                                ": CPU/GPU allocations made now may be overwritten"))
        for c in s.clients:
            if c.kind == "pool" and not c.alive:
                w.append(f"{c.size_kib} KiB at +{c.offset_kib} KiB belong to pid {c.pid} ({c.comm}), which has "
                         f"exited: a mapping or dma-buf it handed on still holds them")
    if s.etnaviv_axi is False:
        w.append("etnaviv's axi_sram switch is off: NPU programs can't use the SRAM")
    return w


def granule_map(s):
    """256 owners: None (free), ("floor",), ("npu", npu_clients), ("pool", Client)."""
    owners = [None] * NGRAN
    if not s.module:
        if s.etnaviv_axi:
            owners = [("floor",)] * NGRAN
        return owners
    floor_g = min(NGRAN, s.floor_kib // GRAN_KIB)
    for g in range(floor_g):
        owners[g] = ("floor",)
    npu = [c for c in s.clients if c.kind == "npu"]
    top_g = min(NGRAN, s.npu_reserved_kib // GRAN_KIB)
    for g in range(top_g):
        owners[g] = ("npu", tuple(c for c in npu if c.size_kib // GRAN_KIB > g))
    for c in s.clients:
        if c.kind != "pool":
            continue
        for g in range(c.offset_kib // GRAN_KIB, min(NGRAN, (c.offset_kib + c.size_kib) // GRAN_KIB)):
            owners[g] = ("pool", c)
    if s.module in ("v2", "v3") and s.pool_used_kib and not s.clients:   # no listing: show the amount, not the place
        used = s.pool_used_kib // GRAN_KIB
        for g in range(NGRAN - used, NGRAN):
            owners[g] = ("pool", Client("pool", 0, "(no listing in " + s.module + ")", 0, s.pool_used_kib, "wc"))
    return owners


def runs(owners):
    out, start = [], 0
    for g in range(1, NGRAN + 1):
        if g == NGRAN or owners[g] != owners[start]:
            out.append((start, g, owners[start]))
            start = g
    return out


def owner_text(o, s):
    if o is None:
        return "free"
    if o[0] == "floor":
        return (f"NPU floor ({kib(s.floor_kib)}): only NPU programs use it" if s.module else
                "alta_sram not loaded: NPU programs may use all 1 MiB")
    if o[0] == "npu":
        who = ", ".join(f"{c.name or c.comm} ({c.pid}, {c.size_kib} KiB {c.flags})" for c in o[1]) or "NPU"
        return f"NPU reservation: {who}"
    c = o[1]
    return f"{c.name or c.comm} (pid {c.pid}): {c.size_kib} KiB {c.flags} at +{c.offset_kib} KiB" + (
        "" if c.alive else " (process exited)")


# --------------------------------------------------------------------------- history + events


class Monitor:
    def __init__(self):
        self.snap = None
        self.history = deque()          # (t, npu_reserved_kib, pool_used_kib, busy)
        self.events = deque(maxlen=300)  # (wall, text)
        self._seen = None
        self._seen_npu = None

    def tick(self):
        s = take_snapshot(self.snap)
        prev = self.snap
        self.snap = s
        busy = s.irq_rate > 0.5
        self.history.append((s.t, s.npu_reserved_kib if s.module else (SRAM_KIB if s.etnaviv_axi and any(
            p.axi_on for p in s.npu_procs) else 0), s.pool_used_kib, busy))
        while self.history and self.history[0][0] < s.t - HISTORY_S:
            self.history.popleft()
        self._diff(prev, s)
        return s

    def _event(self, wall, text):
        self.events.appendleft((wall, text))

    def _diff(self, prev, s):
        if prev is None:
            self._event(s.wall, "monitor started: " + (f"alta_sram {s.module} loaded, floor {kib(s.floor_kib)}"
                                                        if s.module else "alta_sram not loaded"))
        elif prev.module != s.module:
            self._event(s.wall, f"alta_sram {s.module} loaded, floor {kib(s.floor_kib)}" if s.module else
                        "alta_sram unloaded")
        key = lambda c: (c.kind, c.pid, c.offset_kib, c.size_kib, c.flags)
        now = {key(c): c for c in s.clients}
        if self._seen is not None:
            for k, c in now.items():
                if k not in self._seen:
                    what = (f"reserved {kib(c.size_kib)} for the NPU" if c.flags == "reserve" else
                            "claimed the whole SRAM for the NPU" if c.flags == "claim" else
                            f"allocated {kib(c.size_kib)} ({c.flags}) at +{c.offset_kib} KiB")
                    self._event(s.wall, f"{c.name or c.comm} ({c.pid}) {what}")
            for k, c in self._seen.items():
                if k not in now:
                    what = ("dropped its NPU reservation of " + kib(c.size_kib) if c.kind == "npu" else
                            f"freed {kib(c.size_kib)} at +{c.offset_kib} KiB")
                    self._event(s.wall, f"{c.name or c.comm} ({c.pid}) {what}")
        self._seen = now
        npu_now = {p.pid: p for p in s.npu_procs}
        if self._seen_npu is not None:
            for pid, p in npu_now.items():
                if pid not in self._seen_npu:
                    self._event(s.wall, f"{p.name} ({pid}) opened the NPU, Teflon: "
                                        f"{TEFLON_KIND_TEXT.get(p.teflon_kind, p.teflon_kind)}"
                                        f"{', AXI SRAM on' if p.axi_on else ''}")
            for pid, p in self._seen_npu.items():
                if pid not in npu_now:
                    self._event(s.wall, f"{p.name} ({pid}) closed the NPU")
        self._seen_npu = npu_now
        if prev is not None:
            for w in s.warnings:
                if w not in prev.warnings:
                    self._event(s.wall, "WARNING: " + w)

    def averages(self, seconds):
        if not self.history:
            return 0.0, 0.0, 0.0
        t0 = self.history[-1][0] - seconds
        pts = [h for h in self.history if h[0] >= t0]
        n = len(pts)
        return (sum(h[1] for h in pts) / n, sum(h[2] for h in pts) / n, 100.0 * sum(h[3] for h in pts) / n)


# --------------------------------------------------------------------------- text output


def text_bar(s, width=64):
    owners = granule_map(s)
    per = NGRAN // width
    letters, legend, out = {}, [], []
    for i in range(width):
        cell = owners[i * per:(i + 1) * per]
        o = max(cell, key=lambda x: (x is not None, x is not None and x[0] == "pool", x is not None and x[0] == "npu"))
        if o is None:
            out.append(".")
        elif o[0] == "floor":
            out.append("f")
        elif o[0] == "npu":
            out.append("N")
        else:
            c = o[1]
            if c.pid not in letters:
                letters[c.pid] = "ABCDEFGHIJKLMOPQRSTUVWXYZ"[len(letters) % 25]
                legend.append(f"{letters[c.pid]}={c.name or c.comm}({c.pid})")
            out.append(letters[c.pid])
    return "".join(out), legend


def report(s, mon=None):
    L = []
    if not s.module:
        L.append("alta_sram: not loaded - no CPU/GPU sharing; " + (
            "NPU programs may use all 1 MiB (etnaviv axi_sram on)" if s.etnaviv_axi else
            "etnaviv axi_sram off: the SRAM is idle"))
    else:
        L.append(f"alta_sram {s.module}: NPU floor {kib(s.floor_kib)}, NPU reserved {kib(s.npu_reserved_kib)} "
                 f"({s.npu_reservations} reservation{'s' if s.npu_reservations != 1 else ''}"
                 f"{f', {s.npu_claims} claim' if s.npu_claims else ''}), CPU/GPU {kib(s.pool_used_kib)} in "
                 f"{s.pool_allocs} allocation{'s' if s.pool_allocs != 1 else ''}, free {kib(s.free_kib)}")
        bar, legend = text_bar(s)
        L.append(f"  0xff000000 [{bar}] 0xff100000")
        L.append("  N = NPU reservation, f = NPU floor (unreserved), . = free" + (", " + ", ".join(legend) if legend else ""))
        if s.proc_max_kib:
            L.append(f"  per-process cap {kib(s.proc_max_kib)}")
    L.append(f"NPU: {s.irq_rate:,.0f} interrupts/s" + ("" if s.irq_total is not None else " (no interrupt line found)"))
    if s.clients:
        L.append("Holders:")
        for c in sorted(s.clients, key=lambda c: (c.kind != "npu", c.offset_kib)):
            where = f"+{c.offset_kib}..+{c.offset_kib + c.size_kib} KiB"
            L.append(f"  {c.kind:4} {c.pid:>7} {c.name or c.comm:24} {where:20} {c.size_kib:>5} KiB {c.flags}"
                     + ("" if c.alive else " (exited)"))
    if s.npu_procs:
        L.append("NPU programs:")
        for p in s.npu_procs:
            res = sum(c.size_kib for c in s.clients if c.kind == "npu" and c.pid == p.pid)
            L.append(f"  {p.pid:>7} {p.name:24} AXI SRAM {'on ' if p.axi_on else 'off'} "
                     f"Teflon {TEFLON_KIND_TEXT.get(p.teflon_kind, p.teflon_kind)} ({p.teflon_id or '-'})"
                     + (f", reserved {kib(res)}" if res else
                        ", may use all 1 MiB" if p.axi_on and p.teflon_kind == "ignores" else
                        ", uses the floor" if p.axi_on and s.module else ""))
    if mon is not None and len(mon.history) > 1:
        a1, b1, c1 = mon.averages(60)
        a10, b10, c10 = mon.averages(HISTORY_S)
        L.append(f"Average NPU / CPU-GPU / NPU busy: 1 min {a1:.0f} / {b1:.0f} KiB / {c1:.0f}%, "
                 f"10 min {a10:.0f} / {b10:.0f} KiB / {c10:.0f}%")
    for w in s.warnings:
        L.append("WARNING: " + w)
    return "\n".join(L)


def snapshot_json(s):
    d = asdict(s)
    d["held_kib"], d["free_kib"], d["npu_side_kib"] = s.held_kib, s.free_kib, s.npu_side_kib
    return d


# --------------------------------------------------------------------------- icons


def icon_svg(npu8, pool8, alert=False, off=False):
    """16x16: a bar; green = NPU side, yellow = CPU/GPU, empty = free (eighths); orange outline = warning."""
    parts = []
    x = 2.0
    unit = 12.0 / 8
    if npu8:
        parts.append(f'<rect x="{x}" y="5" width="{npu8 * unit:.2f}" height="6" fill="#33d17a"/>')
        x += npu8 * unit
    if pool8:
        parts.append(f'<rect x="{x:.2f}" y="5" width="{pool8 * unit:.2f}" height="6" fill="#f6d32d"/>')
    stroke = "#ffa348" if alert else "#f2f2f2"
    op = ' opacity="0.45"' if off else ""
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
            f'<g{op}><rect x="1.5" y="4.5" width="13" height="7" rx="1.2" fill="none" stroke="{stroke}"/>'
            + "".join(parts) + '<rect x="4" y="2" width="1" height="2" fill="' + stroke + '"/>'
            '<rect x="11" y="2" width="1" height="2" fill="' + stroke + '"/>'
            '<rect x="4" y="12" width="1" height="2" fill="' + stroke + '"/>'
            '<rect x="11" y="12" width="1" height="2" fill="' + stroke + '"/></g></svg>\n')


def icon_name(s):
    if not s.module:
        return "sram-off"
    n8 = min(8, round(8 * s.npu_side_kib / SRAM_KIB))
    p8 = min(8 - n8, round(8 * s.pool_used_kib / SRAM_KIB))
    return f"sram-{'alert-' if s.warnings else ''}{n8}-{p8}"


def write_icons():
    folder = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "sram-status", "icons")
    os.makedirs(folder, exist_ok=True)
    icons = {"sram-off": icon_svg(0, 0, off=True)}
    for n in range(9):
        for p in range(9 - n):
            icons[f"sram-{n}-{p}"] = icon_svg(n, p)
            icons[f"sram-alert-{n}-{p}"] = icon_svg(n, p, alert=True)
    for name, svg in icons.items():
        path = os.path.join(folder, name + ".svg")
        try:
            with open(path) as f:
                if f.read() == svg:
                    continue
        except OSError:
            pass
        with open(path, "w") as f:
            f.write(svg)
    return folder


# --------------------------------------------------------------------------- the window


class MonitorView:
    """The monitor's content (a Gtk.Box), fed by a Monitor; usable in a window or offscreen."""

    def __init__(self, Gtk, Gdk, GdkPixbuf, mon):
        self.Gtk, self.Gdk, self.GdkPixbuf, self.mon = Gtk, Gdk, GdkPixbuf, mon
        self._rows = None
        self._events_shown = None
        G = Gtk
        self.box = G.Box(orientation=G.Orientation.VERTICAL, spacing=8, margin=12)

        self.title = G.Label(xalign=0)
        self.title.set_line_wrap(True)
        self.box.pack_start(self.title, False, False, 0)

        self.infobar = G.InfoBar(message_type=G.MessageType.WARNING)
        self.warn_label = G.Label(xalign=0)
        self.warn_label.set_line_wrap(True)
        self.infobar.get_content_area().add(self.warn_label)
        self.box.pack_start(self.infobar, False, False, 0)

        self.map = Canvas(G, self.GdkPixbuf, 96, self._paint_map)
        self.map.widget.set_has_tooltip(True)
        self.map.widget.connect("query-tooltip", self._map_tooltip)
        self.box.pack_start(self.map.widget, False, False, 0)

        cards = G.Grid(column_spacing=24, row_spacing=2, column_homogeneous=True)
        self.cards = {}
        for i, (key, title) in enumerate([("npu", "NPU side"), ("pool", "CPU / GPU"), ("free", "Free"),
                                          ("act", "NPU activity"), ("avg", "Held on average")]):
            t = G.Label(label=title, xalign=0)
            t.get_style_context().add_class("dim-label")
            v = G.Label(xalign=0)
            v.set_use_markup(True)
            sub = G.Label(xalign=0)
            sub.get_style_context().add_class("dim-label")
            cards.attach(t, i, 0, 1, 1)
            cards.attach(v, i, 1, 1, 1)
            cards.attach(sub, i, 2, 1, 1)
            self.cards[key] = (v, sub)
        self.box.pack_start(cards, False, False, 0)

        nb = G.Notebook()
        self.box.pack_start(nb, True, True, 0)

        # Processes
        self.store = G.ListStore(str, str, str, str, str, str, str, str)
        tv = G.TreeView(model=self.store)
        for i, (name, expand) in enumerate([("Process", True), ("PID", False), ("Uses", False), ("Where", False),
                                            ("Size", False), ("Share", False), ("Teflon", True)]):
            r = G.CellRendererText()
            if name in ("PID", "Size", "Share"):
                r.set_property("xalign", 1.0)
            col = G.TreeViewColumn(name, r, text=i, foreground=7)
            col.set_resizable(True)
            col.set_expand(expand)
            tv.append_column(col)
        sw = G.ScrolledWindow()
        sw.set_min_content_height(150)
        sw.add(tv)
        nb.append_page(sw, G.Label(label="Processes"))

        # History
        self.hist = Canvas(G, self.GdkPixbuf, 200, self._paint_history)
        nb.append_page(self.hist.widget, G.Label(label="History"))

        # Events
        self.events = G.TextView(editable=False, cursor_visible=False, monospace=True)
        self.events.set_left_margin(6)
        esw = G.ScrolledWindow()
        esw.add(self.events)
        nb.append_page(esw, G.Label(label="Events"))

        # Hardware & settings
        self.hw = G.Label(xalign=0, yalign=0, margin=10)
        self.hw.set_use_markup(True)
        self.hw.set_line_wrap(True)
        self.hw.set_selectable(True)
        hsw = G.ScrolledWindow()
        hsw.add(self.hw)
        nb.append_page(hsw, G.Label(label="Hardware & settings"))

    # ---- refresh
    def refresh(self):
        s, mon = self.mon.snap, self.mon
        if s is None:
            return
        esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if s.module:
            how = ("automatic split: NPU programs reserve from the bottom, CPU/GPU allocate from the top"
                   if s.module == "v4" else "claim protocol: NPU gets all of it or the floor" if s.module == "v3"
                   else "fixed split")
            self.title.set_markup(f"<b>AXI SRAM</b>  ·  1 MiB at 0xff000000  ·  alta_sram {s.module}, {how}")
        else:
            self.title.set_markup("<b>AXI SRAM</b>  ·  1 MiB at 0xff000000  ·  alta_sram not loaded: no CPU/GPU "
                                  "sharing" + ("; NPU programs may use all of it" if s.etnaviv_axi else ""))
        if s.warnings:
            self.warn_label.set_text("\n".join(s.warnings))
            self.infobar.show_all()
        else:
            self.infobar.hide()

        def card(key, value, sub):
            v, sl = self.cards[key]
            v.set_markup(f"<span size='x-large'><b>{esc(value)}</b></span>")
            sl.set_text(sub)
        if s.module:
            card("npu", kib(s.npu_side_kib), f"reserved {kib(s.npu_reserved_kib)}, floor {kib(s.floor_kib)}")
            card("pool", kib(s.pool_used_kib), f"{s.pool_allocs} allocation{'s' if s.pool_allocs != 1 else ''}")
            card("free", kib(s.free_kib), f"{100 * s.free_kib / SRAM_KIB:.0f}% of 1 MiB")
        else:
            card("npu", "1 MiB" if s.etnaviv_axi else "-", "no module: all of it" if s.etnaviv_axi else "")
            card("pool", "-", "module not loaded")
            card("free", "-", "")
        n_axi = sum(p.axi_on for p in s.npu_procs)
        card("act", "working" if s.irq_rate > 0.5 else "idle",
             f"{s.irq_rate:,.0f} irq/s, {len(s.npu_procs)} program{'s' if len(s.npu_procs) != 1 else ''}"
             + (f" ({n_axi} with SRAM)" if s.npu_procs else ""))
        a, b, busy = mon.averages(HISTORY_S)
        span = mon.history[-1][0] - mon.history[0][0] if len(mon.history) > 1 else 0
        card("avg", f"{100 * min(SRAM_KIB, a + b) / SRAM_KIB:.0f}%",
             f"last {span_text(max(1, span))}: NPU {a:.0f} + CPU/GPU {b:.0f} KiB, NPU busy {busy:.0f}%")

        rows = []
        dim = None
        for c in sorted(s.clients, key=lambda c: (c.kind != "npu", c.offset_kib)):
            where = f"+{c.offset_kib}…+{c.offset_kib + c.size_kib} KiB"
            teflon = ""
            if c.kind == "npu":
                p = next((p for p in s.npu_procs if p.pid == c.pid), None)
                teflon = f"{TEFLON_KIND_TEXT.get(p.teflon_kind, p.teflon_kind)} ({p.teflon_id})" if p else ""
                uses = "NPU claim" if c.flags == "claim" else "NPU reservation"
            else:
                uses = f"CPU/GPU ({'cached' if c.flags == 'cached' else 'write-combine'})"
            rows.append((c.name or c.comm, str(c.pid), uses, where, kib(c.size_kib),
                         f"{100 * c.size_kib / SRAM_KIB:.1f}%", teflon, dim if c.alive else "#888888"))
        held = {c.pid for c in s.clients if c.kind == "npu"}
        for p in s.npu_procs:
            if p.pid in held:
                continue
            ignores = p.axi_on and p.teflon_kind == "ignores"
            uses = ("NPU (any of it!)" if ignores and s.module else "NPU (floor)" if p.axi_on and s.module else
                    "NPU (all 1 MiB)" if p.axi_on else "NPU, no SRAM")
            where = "+0…+1024 KiB" if ignores or (p.axi_on and not s.module) else (
                f"+0…+{s.floor_kib} KiB" if p.axi_on else "")
            rows.append((p.name, str(p.pid), uses, where,
                         "", "", f"{TEFLON_KIND_TEXT.get(p.teflon_kind, p.teflon_kind)} ({p.teflon_id or '-'})",
                         C_WARN_HEX if p.teflon_kind == "ignores" and p.axi_on else dim))
        if rows != self._rows:
            self.store.clear()
            for r in rows:
                self.store.append(list(r))
            self._rows = rows

        ev = list(mon.events)
        if ev != self._events_shown:
            self.events.get_buffer().set_text(
                "\n".join(time.strftime("%H:%M:%S ", time.localtime(w)) + t for w, t in ev))
            self._events_shown = ev

        self.hw.set_markup(self._hw_text(s, esc))
        fg = self.box.get_style_context().get_color(self.Gtk.StateFlags.NORMAL)
        self.fg = (fg.red, fg.green, fg.blue)
        self.map.redraw()
        self.hist.redraw()

    def _hw_text(self, s, esc):
        L = ["<b>The memory</b>",
             "1 MiB of on-chip SRAM, physical 0xff000000–0xff0fffff, in the A311D's system memory map beside the NPU "
             "(datasheet: \"AXI_SRAM\"). Handed out in 256 granules of 4 KiB.",
             "",
             "<b>Measured on this board (2026-11-29/30)</b>",
             "CPU, cached miss: 59 ns (DDR 133–159 ns); with 3 threads saturating DDR 92–103 ns (DDR 398–884 ns).",
             "Mali GPU via dma-buf: 396 ns latency (DDR 437–636 ns), 347 ns under CPU DDR load (DDR 898–1258 ns).",
             "NPU: the upscaler's column strips through it run 1.6× faster (n16 540p 22.84 → 14.32 ms); half of it "
             "costs MobileNet and the n16 strips nothing measurable.",
             "",
             "<b>Module alta_sram</b>"]
        if s.module:
            L += [f"Version: {s.module}" + ("  (automatic split)" if s.module == "v4" else ""),
                  f"NPU floor (npu_kib): {kib(s.floor_kib)} — only NPU programs use it",
                  f"Per-process CPU/GPU cap (proc_max_kib): {kib(s.proc_max_kib) if s.proc_max_kib else 'none'}",
                  f"Cached CPU mappings (allow_cached): {'allowed' if s.allow_cached else 'refused'}",
                  f"Live: NPU reserved {kib(s.npu_reserved_kib)} in {s.npu_reservations}, claims {s.npu_claims}; "
                  f"CPU/GPU {kib(s.pool_used_kib)} in {s.pool_allocs}",
                  "Settings change as root, e.g. <tt>echo 256 | sudo tee /sys/module/alta_sram/parameters/proc_max_kib</tt>"]
        else:
            L += ["Not loaded. Without it NPU programs may use all of the SRAM and the CPU/GPU none."]
        L += ["",
              "<b>How the automatic split works (v4)</b>",
              "CPU/GPU allocations are placed from the top down, never below the floor and never inside an NPU "
              "reservation. An NPU program (Teflon automatic-split build) reserves everything nobody else holds, plans "
              "its tensors into it, then trims the reservation to what the plan uses. NPU programs share the reserved "
              "part (each inference is one submit, and submits run one at a time). A program whose plan fits the floor "
              "keeps no reservation.",
              "",
              "<b>NPU driver</b>",
              "etnaviv axi_sram switch: " + ("on" if s.etnaviv_axi else "off" if s.etnaviv_axi is False else "absent"),
              "NPU programs use the SRAM when started with ETNA_ML_AXI_SRAM=all (the kit scripts and the upscaler do)."]
        return "\n".join(esc(l) if not l.startswith("<b>") and "<tt>" not in l else l for l in L)

    # ---- drawing (pycairo into an image: python3-gi-cairo isn't installed, so no GTK draw callbacks)
    fg = (0.85, 0.85, 0.85)

    @staticmethod
    def _bar_geom(W):
        return 8, W - 16, 24, 40          # x0, width, y, height

    def _paint_map(self, cr, W, H):
        s = self.mon.snap
        if s is None:
            return
        fg = self.fg
        x0, bw, y, bh = self._bar_geom(W)
        unit = bw / NGRAN
        owners = granule_map(s)
        rr = runs(owners)
        cr.set_line_width(1)
        for a, b, o in rr:
            x, wd = x0 + a * unit, (b - a) * unit
            if o is None:
                cr.set_source_rgba(*C_FREE, 0.12)
                cr.rectangle(x, y, wd, bh)
                cr.fill()
            elif o[0] == "floor":
                cr.set_source_rgba(*C_FLOOR, 0.14)
                cr.rectangle(x, y, wd, bh)
                cr.fill()
                cr.save()
                cr.rectangle(x, y, wd, bh)
                cr.clip()
                cr.set_source_rgba(*C_FLOOR, 0.5)
                for k in range(-bh, int(wd) + 1, 7):
                    cr.move_to(x + k, y + bh)
                    cr.line_to(x + k + bh, y)
                cr.stroke()
                cr.restore()
            else:
                cr.set_source_rgb(*(C_NPU if o[0] == "npu" else pool_colour(o[1].pid)))
                cr.rectangle(x, y, wd, bh)
                cr.fill()
        cr.set_source_rgba(*fg, 0.4)
        for a, b, o in rr[1:]:
            cr.move_to(round(x0 + a * unit) + 0.5, y)
            cr.line_to(round(x0 + a * unit) + 0.5, y + bh)
        cr.stroke()
        cr.set_source_rgba(*fg, 0.6)
        cr.rectangle(x0 + 0.5, y + 0.5, bw - 1, bh - 1)
        cr.stroke()
        if s.module and 0 < s.floor_kib < SRAM_KIB:
            fx = round(x0 + s.floor_kib / GRAN_KIB * unit) + 0.5
            cr.set_source_rgba(*fg, 0.9)
            cr.set_dash([3, 2])
            cr.move_to(fx, y - 5)
            cr.line_to(fx, y + bh + 4)
            cr.stroke()
            cr.set_dash([])
        for a, b, o in rr:
            if o is None:
                t = f"free {kib((b - a) * GRAN_KIB)}"
            elif o[0] == "floor":
                t = "NPU floor" if s.module else "NPU, all of it (no module)"
            elif o[0] == "npu":
                t = f"NPU {kib(b * GRAN_KIB)}"
            else:
                t = f"{o[1].name or o[1].comm} {kib((b - a) * GRAN_KIB)}"
            wd = (b - a) * unit
            light = o is not None and o[0] in ("npu", "pool")
            for cand in (t, t.split(" ")[-2] + " " + t.split(" ")[-1] if " " in t else t, kib((b - a) * GRAN_KIB)):
                if text_width(cr, cand, 11) + 8 < wd:
                    ink = (0.08, 0.08, 0.08) if o is not None and o[0] == "npu" else (1, 1, 1) if light else fg
                    draw_text(cr, x0 + a * unit + wd / 2, y + bh / 2, cand, 11, ink,
                              1.0 if light else 0.85, anchor="center", bold=light)
                    break
        for off in (0, 256, 512, 768, 1024):
            tx = x0 + off / GRAN_KIB * unit
            label = "0xff000000" if off == 0 else "0xff100000" if off == SRAM_KIB else f"+{off} KiB"
            if s.module and off == s.floor_kib:
                label += " (floor)"
            tw = text_width(cr, label, 10)
            draw_text(cr, min(max(x0, tx - tw / 2), x0 + bw - tw), y + bh + 12, label, 10, fg, 0.7)
        draw_text(cr, x0, 9, "NPU programs: from offset 0 up", 10, fg, 0.7)
        draw_text(cr, x0 + bw, 9, "CPU / GPU allocations: from the top down", 10, fg, 0.7, anchor="right")

    def _map_tooltip(self, w, x, y, keyboard, tooltip):
        s = self.mon.snap
        if s is None:
            return False
        x0, bw, by, bh = self._bar_geom(w.get_allocated_width())
        if not (x0 <= x < x0 + bw and by <= y < by + bh):
            return False
        g = min(NGRAN - 1, int((x - x0) / bw * NGRAN))
        o = granule_map(s)[g]
        tooltip.set_text(f"+{g * GRAN_KIB} KiB (0x{SRAM_PHYS + g * GRAN_KIB * 1024:08x})\n{owner_text(o, s)}")
        return True

    def _paint_history(self, cr, W, H):
        mon, fg = self.mon, self.fg
        x0, x1, y0, y1 = 52, W - 12, 12, H - 44      # plot area
        ph = y1 - y0
        now = mon.history[-1][0] if mon.history else time.monotonic()
        win = min(HISTORY_S, max(60.0, now - mon.history[0][0])) if mon.history else 60.0   # grows to 10 min
        X = lambda t: x1 - (now - t) / win * (x1 - x0)
        Y = lambda k: y1 - k / SRAM_KIB * ph
        cr.set_line_width(1)
        for k, label in ((0, "0"), (256, "256"), (512, "512"), (768, "768"), (1024, "1 MiB")):
            cr.set_source_rgba(*fg, 0.15)
            cr.move_to(x0, round(Y(k)) + 0.5)
            cr.line_to(x1, round(Y(k)) + 0.5)
            cr.stroke()
            draw_text(cr, x0 - 6, Y(k), label, 10, fg, 0.7, anchor="right")
        pts = list(mon.history)
        if len(pts) > 1:
            def area(lo, hi, rgb, alpha):
                cr.set_source_rgba(*rgb, alpha)
                cr.move_to(X(pts[0][0]), Y(lo(pts[0])))
                for p in pts:
                    cr.line_to(X(p[0]), Y(hi(p)))
                for p in reversed(pts):
                    cr.line_to(X(p[0]), Y(lo(p)))
                cr.close_path()
                cr.fill()
            area(lambda p: 0, lambda p: p[1], C_NPU, 0.8)
            area(lambda p: p[1], lambda p: min(SRAM_KIB, p[1] + p[2]), C_POOL, 0.8)
            cr.set_source_rgba(*C_NPU, 0.95)
            for i in range(1, len(pts)):
                if pts[i][3]:
                    cr.rectangle(X(pts[i - 1][0]), y1 + 5, max(1.0, X(pts[i][0]) - X(pts[i - 1][0])), 5)
            cr.fill()
        s = mon.snap
        if s is not None and s.module and 0 < s.floor_kib < SRAM_KIB:
            cr.set_source_rgba(*fg, 0.8)
            cr.set_dash([3, 2])
            cr.move_to(x0, round(Y(s.floor_kib)) + 0.5)
            cr.line_to(x1, round(Y(s.floor_kib)) + 0.5)
            cr.stroke()
            cr.set_dash([])
        ly = y1 + 22
        draw_text(cr, x0, ly, f"{span_text(win)} ago", 10, fg, 0.7)
        draw_text(cr, x1, ly, "now", 10, fg, 0.7, anchor="right")
        items = [(C_NPU, "NPU reserved", "box"), (C_POOL, "CPU / GPU", "box"), (C_NPU, "NPU busy", "strip"),
                 (fg, "NPU floor", "dash")]
        total = sum(16 + text_width(cr, t, 10) + 18 for _, t, _ in items)
        x = (x0 + x1 - total) / 2
        for rgb, t, kind in items:
            cr.set_source_rgba(*rgb, 0.9)
            if kind == "box":
                cr.rectangle(x, ly - 5, 11, 10)
                cr.fill()
            elif kind == "strip":
                cr.rectangle(x, ly - 2, 11, 5)
                cr.fill()
            else:
                cr.set_dash([3, 2])
                cr.move_to(x, ly + 0.5)
                cr.line_to(x + 11, ly + 0.5)
                cr.stroke()
                cr.set_dash([])
            draw_text(cr, x + 16, ly, t, 10, fg, 0.8)
            x += 16 + text_width(cr, t, 10) + 18


def span_text(sec):
    sec = int(round(sec))
    return f"{sec} s" if sec < 60 else f"{sec // 60} min" if sec % 60 == 0 else f"{sec // 60} min {sec % 60} s"


def _font(cr, size, bold=False):
    import cairo
    cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)
    fo = cairo.FontOptions()
    fo.set_antialias(cairo.ANTIALIAS_GRAY)   # subpixel AA leaves coloured fringes in an image
    fo.set_hint_style(cairo.HINT_STYLE_SLIGHT)
    cr.set_font_options(fo)


def text_width(cr, t, size, bold=False):
    _font(cr, size, bold)
    return cr.text_extents(t).x_advance


def draw_text(cr, x, ymid, t, size, rgb, alpha=1.0, anchor="left", bold=False):
    """Text vertically centred on ymid."""
    _font(cr, size, bold)
    ext = cr.text_extents(t)
    fx = cr.font_extents()             # ascent, descent, height, ...
    if anchor == "center":
        x -= ext.x_advance / 2
    elif anchor == "right":
        x -= ext.x_advance
    cr.set_source_rgba(*rgb, alpha)
    cr.move_to(x, ymid + (fx[0] - fx[1]) / 2)
    cr.show_text(t)


class Canvas:
    """A fixed-height picture as wide as its slot, painted with pycairo and shown as a pixbuf."""

    def __init__(self, Gtk, GdkPixbuf, height, paint):
        self.GdkPixbuf, self.H, self.paint, self.W = GdkPixbuf, height, paint, 0
        # EXTERNAL: the picture may be wider than the slot without making the window wider, so it can shrink
        self.widget = Gtk.ScrolledWindow()
        self.widget.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)
        self.widget.set_size_request(480, height)
        self.widget.set_hexpand(True)
        self.image = Gtk.Image(xalign=0, yalign=0)
        self.widget.add(self.image)
        self.widget.connect("size-allocate", self._alloc)

    def _alloc(self, w, rect):
        if rect.width != self.W:
            self.W = rect.width
            self.redraw()

    def redraw(self):
        import io
        import cairo
        W, H = max(200, self.W or 760), self.H
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        cr = cairo.Context(surf)
        self.paint(cr, W, H)
        buf = io.BytesIO()
        surf.write_to_png(buf)
        loader = self.GdkPixbuf.PixbufLoader.new_with_type("png")
        loader.write(buf.getvalue())
        loader.close()
        self.image.set_from_pixbuf(loader.get_pixbuf())


C_WARN_HEX = "#e08a1e"


def gtk_modules():
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import Gdk, GdkPixbuf, GLib, Gtk
    return Gtk, Gdk, GLib, GdkPixbuf


class WindowApp:
    def __init__(self, Gtk, Gdk, GLib, GdkPixbuf, mon, quit_on_close):
        self.Gtk, self.mon = Gtk, mon
        self.win = Gtk.Window(title="AXI SRAM Monitor")
        self.win.set_default_size(900, 700)
        self.win.set_icon_name("utilities-system-monitor")
        self.view = MonitorView(Gtk, Gdk, GdkPixbuf, mon)
        self.win.add(self.view.box)
        if quit_on_close:
            self.win.connect("destroy", lambda *_: Gtk.main_quit())
        else:
            self.win.connect("delete-event", lambda *_: self.win.hide() or True)

    def show(self):
        self.win.show_all()
        self.view.refresh()
        self.win.present()


class TrayApp:
    def __init__(self, Gtk, Gdk, GLib, GdkPixbuf, AppIndicator, interval, label):
        self.Gtk, self.GLib = Gtk, GLib
        self.mon = Monitor()
        self.label = label
        self.window = WindowApp(Gtk, Gdk, GLib, GdkPixbuf, self.mon, quit_on_close=False)
        self.indicator = AppIndicator.Indicator.new_with_path(
            APP_ID, "sram-off", AppIndicator.IndicatorCategory.HARDWARE, write_icons())
        self.indicator.set_title("AXI SRAM")
        self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        menu = Gtk.Menu()
        self.lines = []
        for _ in range(4):
            it = Gtk.MenuItem(label="")
            it.set_sensitive(False)
            menu.append(it)
            self.lines.append(it)
        menu.append(Gtk.SeparatorMenuItem())
        open_item = Gtk.MenuItem(label="Open AXI SRAM Monitor…")
        open_item.connect("activate", lambda *_: self.window.show())
        menu.append(open_item)
        quit_item = Gtk.MenuItem(label="Quit")
        quit_item.connect("activate", lambda *_: Gtk.main_quit())
        menu.append(quit_item)
        menu.show_all()
        self.indicator.set_menu(menu)
        self.indicator.set_secondary_activate_target(open_item)
        self._tick()
        GLib.timeout_add(int(interval * 1000), self._tick)

    def _tick(self):
        try:
            s = self.mon.tick()
        except Exception as e:  # never let the indicator die
            print(f"sram-status: {e!r}", file=sys.stderr)
            return True
        self.indicator.set_icon_full(icon_name(s), "AXI SRAM")
        if s.module:
            l1 = f"NPU {kib(s.npu_side_kib)} · CPU/GPU {kib(s.pool_used_kib)} · free {kib(s.free_kib)}"
        else:
            l1 = "alta_sram not loaded" + (" · NPU may use all 1 MiB" if s.etnaviv_axi else "")
        pool = sorted((c for c in s.clients if c.kind == "pool"), key=lambda c: -c.size_kib)
        npu = [c for c in s.clients if c.kind == "npu"]
        l2 = ("NPU: " + ", ".join(f"{c.name or c.comm} {kib(c.size_kib)}" for c in npu)) if npu else (
            f"NPU: {len(s.npu_procs)} program(s), no reservation" if s.npu_procs else "NPU: no programs")
        l3 = ("CPU/GPU: " + ", ".join(f"{c.name or c.comm} {kib(c.size_kib)}" for c in pool[:3])
              + (f" +{len(pool) - 3}" if len(pool) > 3 else "")) if pool else "CPU/GPU: nothing allocated"
        l4 = ("⚠ " + s.warnings[0][:90]) if s.warnings else f"NPU {s.irq_rate:,.0f} interrupts/s"
        for it, text in zip(self.lines, (l1, l2, l3, l4)):
            it.set_label(text)
        if self.label:
            self.indicator.set_label(f"{100 * s.held_kib // SRAM_KIB}%" if s.module else "", "100%")
        if self.window.win.get_visible():
            self.window.view.refresh()
        return True


def run_tray(interval, label):
    Gtk, Gdk, GLib, GdkPixbuf = gtk_modules()
    import gi
    try:
        gi.require_version("AyatanaAppIndicator3", "0.1")
        from gi.repository import AyatanaAppIndicator3
    except (ValueError, ImportError):
        sys.exit("sram-status: the top-bar indicator needs AyatanaAppIndicator3; try --window")
    TrayApp(Gtk, Gdk, GLib, GdkPixbuf, AyatanaAppIndicator3, interval, label)
    Gtk.main()


def run_window(interval):
    Gtk, Gdk, GLib, GdkPixbuf = gtk_modules()
    mon = Monitor()
    app = WindowApp(Gtk, Gdk, GLib, GdkPixbuf, mon, quit_on_close=True)
    mon.tick()
    app.show()

    def tick():
        mon.tick()
        app.view.refresh()
        return True
    GLib.timeout_add(int(interval * 1000), tick)
    Gtk.main()


def run_snapshot(path, ticks, interval):
    """Render the window offscreen into a PNG after a few samples (tests, screenshots)."""
    Gtk, Gdk, GLib, GdkPixbuf = gtk_modules()
    mon = Monitor()
    view = MonitorView(Gtk, Gdk, GdkPixbuf, mon)
    off = Gtk.OffscreenWindow()
    off.set_default_size(820, 560)
    off.add(view.box)
    for i in range(ticks):
        mon.tick()
        if i + 1 < ticks:
            time.sleep(interval)
    off.show_all()
    view.refresh()
    nb = [c for c in view.box.get_children() if isinstance(c, Gtk.Notebook)][0]
    pages = []
    for page in range(nb.get_n_pages()):
        nb.set_current_page(page)
        for _ in range(20):
            while Gtk.events_pending():
                Gtk.main_iteration()
            time.sleep(0.01)
        pb = off.get_pixbuf()
        p = path if page == 0 else re.sub(r"(\.png)?$", f"-{page}.png", path, count=1)
        pb.savev(p, "png", [], [])
        pages.append(p)
    print("\n".join(pages))


# --------------------------------------------------------------------------- install


DESKTOP = """[Desktop Entry]
Type=Application
Name={name}
Comment=Who uses the 1 MiB AXI SRAM: NPU programs, CPU and GPU, live
Exec={exec}
Icon=utilities-system-monitor
Terminal=false
Categories=System;Monitor;
X-GNOME-Autostart-enabled=true
"""


def _q(a):
    return '"' + a.replace("\\", "\\\\").replace('"', '\\"') + '"' if re.search(r"[\s\"'\\$`]", a) else a


def install(enable):
    cfg = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    data = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    auto = os.path.join(cfg, "autostart", f"{APP_ID}.desktop")
    menu = os.path.join(data, "applications", f"{APP_ID}.desktop")
    if not enable:
        for p in (auto, menu):
            try:
                os.remove(p)
                print(f"removed {p}")
            except FileNotFoundError:
                pass
        return
    py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    me = os.path.abspath(__file__)
    for p, name, args in ((auto, "AXI SRAM Status", [py, me]), (menu, "AXI SRAM Monitor", [py, me, "--window"])):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(DESKTOP.format(name=name, exec=" ".join(_q(a) for a in args)))
        print(f"wrote {p}")
    print("The indicator now starts at login; 'AXI SRAM Monitor' in the app menu opens the window alone.")


# --------------------------------------------------------------------------- main


def main():
    global ROOT
    ap = argparse.ArgumentParser(description="AXI SRAM monitor (alta_sram)")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--window", action="store_true", help="the monitor window alone")
    m.add_argument("--watch", action="store_true", help="live view in the terminal")
    m.add_argument("--once", action="store_true", help="one report")
    m.add_argument("--install", action="store_true", help="start the indicator at login")
    m.add_argument("--uninstall", action="store_true")
    m.add_argument("--snapshot", metavar="PNG", help=argparse.SUPPRESS)
    ap.add_argument("--json", action="store_true", help="with --once: JSON")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (default 1)")
    ap.add_argument("--label", action="store_true", help="indicator: show the held percentage beside the icon")
    ap.add_argument("--ticks", type=int, default=3, help=argparse.SUPPRESS)
    ap.add_argument("--root", default="/", help=argparse.SUPPRESS)   # fake /sys + /proc + /dev, for tests
    a = ap.parse_args()
    ROOT = a.root
    if a.install or a.uninstall:
        return install(a.install)
    if a.once:
        prev = take_snapshot()
        time.sleep(min(a.interval, 0.5))
        s = take_snapshot(prev)
        print(json.dumps(snapshot_json(s), indent=1) if a.json else report(s))
        return
    if a.watch:
        mon = Monitor()
        try:
            while True:
                s = mon.tick()
                sys.stdout.write("\x1b[H\x1b[2J" + time.strftime("%H:%M:%S  ") + report(s, mon) + "\n\nRecent:\n" +
                                 "\n".join(time.strftime("  %H:%M:%S ", time.localtime(w)) + t
                                           for w, t in list(mon.events)[:8]) + "\n")
                sys.stdout.flush()
                time.sleep(a.interval)
        except KeyboardInterrupt:
            return
    if a.snapshot:
        return run_snapshot(a.snapshot, a.ticks, a.interval)
    if a.window:
        return run_window(a.interval)
    run_tray(max(0.5, a.interval), a.label)


if __name__ == "__main__":
    main()
