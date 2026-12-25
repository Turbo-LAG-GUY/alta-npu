#!/home/jordan/Documents/AI_Projects/.venv/bin/python
"""fpgafs.py: the Tang Nano 20K hang recorder as a folder for the Files app (FUSE), plus its TF card's file store.

  fpgafs.py MOUNTPOINT [--sock PATH] [--cache DIR] [--seed FILE] [--sync SECONDS]
  fpgafs.py attach|detach|format [--mount DIR] [--force]

Everything goes through the recorder daemon's socket (fpgarec.py): this never opens the serial port, so the
recorder keeps recording. The recorder's files can't be written: the folder offers no daemon operation that changes
the recorder (no clear, mark, gap, led, nn load/save).

The one writable file is storage.img (firmware v9, once the card has been split): the card's second partition, a
FAT32 filesystem, as a disk image. 'fpgafs.py attach' hands it to udisks as a loop device so GNOME shows it like a
USB stick ('detach' or Eject in Files undoes that); 'format' puts a new FAT32 filesystem on an empty store. Writes go
to the card before they return; reads come from a local copy of what was read before (--cache), which is dropped
whenever the FPGA restarts or this program didn't stop cleanly, so it can't go stale. Mounting it needs
user_allow_other in /etc/fuse.conf (root step 315): udisksd, running as root, must reach the image.

The recorded log is served from a local copy (--cache, on ~/Documents): the daemon serves one client at a time and
a full ring read takes minutes, so the copy is seeded once (from --seed, a full `fpgarec.py dump --all` file, or
else by one full read) and then only the new bytes are fetched, every --sync seconds (default 120) and when a log
file is opened (at most every 15 s). Live files (status, predictor) are rate-limited the same way: opening them
asks the daemon at most every few seconds, whatever the file manager does.

Layout:
  README.txt               this description, short
  status.txt               live: ring, boots, warnings, predictor outputs, LED, firmware (rate-limited)
  log/all.txt              the whole recorded log, oldest first
  log/last-hour.txt        the newest hour (by the Alta's wall= stamps)
  log/last-day.txt         the newest 24 hours
  log/by-day/DATE.txt      one file per day (local date of the wall= stamps)
  log/by-boot/...txt       one file per Alta boot (b= id), named by its first stamp
  predictor/info.txt       live: the FPGA predictor's counters (nn info)
  predictor/live-image.tp  live: a snapshot of the predictor image (nn get; at most once a minute)
  incidents                link to the daemon's saved ring tails (incident dumps)
  storage.img              the file store's partition (only with firmware v9 and a split card)
"""
import argparse
import datetime
import errno
import glob
import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time

from fuse import FUSE, FuseOSError, Operations

HOME = os.path.expanduser("~")
RUNDIR = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/fpgarec-{os.getuid()}"
SOCKS = [os.path.join(RUNDIR, "alta-fpga-recorder.sock"), "/run/alta-fpga-recorder/recorder.sock"]
DEFAULT_CACHE = os.path.join(HOME, "Documents/AI_Projects/fpga-recorder/cache")
DUMPS = os.path.join(HOME, "Documents/AI_Projects/fpga-recorder/dumps")
LIVE_TTL = {"status.txt": 5, "predictor/info.txt": 10, "predictor/live-image.tp": 60}
OPEN_SYNC_MIN = 15          # a log file opened syncs the copy at most this often
WALL = re.compile(rb" wall=(\d+)")
BOOT = re.compile(rb" b=([0-9a-f]{8})")
STORE = "storage.img"
PAGE = 4096                 # local-copy granule (8 blocks)
REQ_BLOCKS = 64             # blocks per daemon 'blk r' / 'blk w' request (the daemon's cap)
Z_BLOCKS = 16384            # blocks per daemon 'blk z' request
STORE_WAIT = 60             # s a store read/write keeps retrying while the port is away (a release, a restart)
CACHE_CAP = 4 << 30         # the local copy of the store is emptied when it holds this much
PERMANENT = re.compile(r"ERR range|ERR off|unknown operation|blk needs|blocks per request|need \d+ bytes")


def log(msg):
    print(f"fpgafs: {msg}", file=sys.stderr, flush=True)


class Daemon:
    """Client of the fpgarec.py daemon socket, one request at a time from this process."""

    def __init__(self, sock):
        self.socks = [sock] if sock else SOCKS
        self.lock = threading.Lock()

    def ask(self, op, arg="", timeout=60, data=b""):
        """-> (True, payload bytes) or (False, error text). Never raises for daemon trouble."""
        with self.lock:
            for path in self.socks:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.connect(path)
                    break
                except OSError:
                    s.close()
                    s = None
            if s is None:
                return False, "the recorder daemon isn't running (no socket at " + " or ".join(self.socks) + ")"
            try:
                s.settimeout(timeout)
                s.sendall(f"{op} {arg}".strip().encode() + b"\n" + data)
                parts = []
                while True:
                    chunk = s.recv(1 << 20)
                    if not chunk:
                        break
                    parts.append(chunk)
            except OSError as e:
                return False, f"daemon: {e}"
            finally:
                s.close()
        head, _, payload = b"".join(parts).partition(b"\n")
        if not head.startswith(b"OK"):
            return False, head.decode(errors="replace").removeprefix("ERR ").strip() or "empty reply from the daemon"
        return True, payload


class Ring:
    """Local copy of the recorder ring (ring.txt = stream bytes from the ring's tail) plus a day/boot index."""

    def __init__(self, daemon, cache, seed=None):
        self.d, self.dir, self.seed = daemon, cache, seed
        os.makedirs(cache, exist_ok=True)
        self.path = os.path.join(cache, "ring.txt")
        self.meta_path = os.path.join(cache, "meta.json")
        self.lock = threading.RLock()
        self.meta = None
        try:
            with open(self.meta_path) as f:
                self.meta = json.load(f)
            if os.path.getsize(self.path) != self.meta["end"] - self.meta["tail"]:
                log("cache size doesn't match its meta; reseeding")
                self.meta = None
        except (OSError, ValueError, KeyError):
            self.meta = None
        self.reset_index()
        self.last_sync = 0.0
        self.last_error = None
        self.sync_lock = threading.Lock()
        if self.meta:
            self.index_new()

    # ---- index
    def reset_index(self):
        self.days, self.boots, self.stamps = {}, {}, []     # stamps: (wall, file position) of each stamped line
        self.indexed, self.cur_day, self.cur_boot, self.last_wall = 0, "undated", None, 0

    @staticmethod
    def add_range(ranges, a, b):
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])

    def index_new(self):
        with self.lock, open(self.path, "rb") as f:
            f.seek(self.indexed)
            data = f.read()
            pos = self.indexed
            cut = data.rfind(b"\n") + 1                        # whole lines only
            for line in data[:cut].split(b"\n")[:-1]:
                end = pos + len(line) + 1
                m = WALL.search(line)
                if m:
                    w = int(m.group(1))
                    self.last_wall = w
                    self.cur_day = datetime.datetime.fromtimestamp(w).strftime("%Y-%m-%d")
                    self.stamps.append((w, pos))
                mb = BOOT.search(line)
                if mb:
                    b = mb.group(1).decode()
                    if b not in self.boots:
                        first = datetime.datetime.fromtimestamp(self.last_wall).strftime("%Y-%m-%d_%H%M") \
                            if self.last_wall else "undated"
                        self.boots[b] = {"name": f"{first}_boot-{b}.txt", "ranges": [], "wall": self.last_wall}
                    self.cur_boot = b
                if self.cur_boot:
                    self.add_range(self.boots[self.cur_boot]["ranges"], pos, end)
                    self.boots[self.cur_boot]["wall"] = self.last_wall or self.boots[self.cur_boot]["wall"]
                self.add_range(self.days.setdefault(self.cur_day, []), pos, end)
                pos = end
            self.indexed = pos

    # ---- copy
    def size(self):
        return self.meta["end"] - self.meta["tail"] if self.meta else 0

    def _save_meta(self):
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.meta, f)
        os.replace(tmp, self.meta_path)

    def _seed(self, tail, head):
        """Start the copy: from the --seed file if it fits this ring, else one full read through the daemon."""
        if self.seed and os.path.exists(self.seed):
            n = os.path.getsize(self.seed)
            if tail + n <= head:
                log(f"seeding the copy from {self.seed} ({n} bytes)")
                with open(self.seed, "rb") as src, open(self.path + ".tmp", "wb") as dst:
                    while True:
                        b = src.read(1 << 20)
                        if not b:
                            break
                        dst.write(b)
                os.replace(self.path + ".tmp", self.path)
                self.meta = {"tail": tail, "end": tail + n}
                self._save_meta()
                return True
            log(f"--seed {self.seed} doesn't fit this ring (tail {tail:#x}, head {head:#x}); reading it all instead")
        log("reading the whole ring through the daemon once (this takes minutes)")
        ok, data = self.d.ask("tail", "0", timeout=1800)
        if not ok:
            self.last_error = data
            return False
        with open(self.path + ".tmp", "wb") as dst:
            dst.write(data)
        os.replace(self.path + ".tmp", self.path)
        self.meta = {"tail": tail, "end": tail + len(data)}       # a full read starts at the tail and ends at a head
        self._save_meta()
        return True

    def _last_line(self):
        with open(self.path, "rb") as f:
            f.seek(max(0, self.size() - 1024))
            tail = f.read()
        return tail.rstrip(b"\n").rsplit(b"\n", 1)[-1] + b"\n"

    def sync(self):
        """Fetch what the ring gained since the copy's end. Safe to call from several threads."""
        if not self.sync_lock.acquire(blocking=False):
            return
        try:
            self.last_sync = time.monotonic()
            ok, st = self.d.ask("status")
            if not ok:
                self.last_error = st
                return
            f = dict(kv.split("=", 1) for kv in st.decode(errors="replace").split()[1:] if "=" in kv)
            head, tail = int(f["head"], 16), int(f["tail"], 16)
            with self.lock:
                if self.meta and head < self.meta["end"]:
                    keep = os.path.join(self.dir, "ring-before-clear-%d.txt" % int(time.time()))
                    log(f"the ring is shorter than the copy (cleared?): keeping the old copy as {keep}")
                    os.replace(self.path, keep)
                    self.meta = None
                    self.reset_index()
                if not self.meta:
                    if not self._seed(tail, head):
                        return
                    self.reset_index()
                    self.index_new()
                    self.last_error = None
                    return
                n = head - self.meta["end"]
                if n <= 0:
                    self.last_error = None
                    return
                last = self._last_line()
            for extra in (8192, 65536 + 2 * n):
                ok, data = self.d.ask("tail", str(n + extra), timeout=600)
                if not ok:
                    self.last_error = data
                    return
                i = data.find(last)
                if i >= 0:
                    new = data[i + len(last):]
                    break
            else:
                self.last_error = "couldn't line the new bytes up with the copy; will retry"
                log(self.last_error)
                return
            with self.lock:
                with open(self.path, "ab") as out:
                    out.write(new)
                self.meta["end"] += len(new)
                self._save_meta()
                self.index_new()
            self.last_error = None
        finally:
            self.sync_lock.release()

    def read(self, ranges, size, offset):
        """size bytes at offset of the file made of `ranges` (positions in ring.txt)."""
        out = []
        with open(self.path, "rb") as f:
            for a, b in ranges:
                n = b - a
                if offset >= n:
                    offset -= n
                    continue
                take = min(size, n - offset)
                out.append(os.pread(f.fileno(), take, a + offset))
                size -= take
                offset = 0
                if size <= 0:
                    break
        return b"".join(out)

    def since(self, seconds):
        """Ranges from the first line stamped within `seconds` of the newest stamp to the end."""
        with self.lock:
            if not self.stamps:
                return []
            lo = self.stamps[-1][0] - seconds
            i, j = 0, len(self.stamps)
            while i < j:                                        # stamps are nearly sorted; good enough for a cut
                k = (i + j) // 2
                if self.stamps[k][0] < lo:
                    i = k + 1
                else:
                    j = k
            start = self.stamps[min(i, len(self.stamps) - 1)][1]
            return [[start, self.indexed]]


class Store:
    """The TF card's file partition (firmware v9) as one disk image, through the daemon's blk ops, with a sparse
    local copy (cache_dir/store-cache.img + a bitmap of the 4 KiB pages it holds)."""

    def __init__(self, daemon, cache_dir):
        self.d, self.dir = daemon, cache_dir
        self.lock = threading.RLock()
        self.files = None               # (p2 start lba, blocks) while the daemon reports a file store
        self.boots = None               # FPGA firmware starts when the local copy was (re)opened
        self.state = "not checked yet"
        self.cache = None               # fd of the local copy
        self.valid = None               # bytearray: a bit per page held in the local copy
        self.held = 0                   # pages held
        self.mtime = time.time()
        self.last_error = None
        self.stats = {"card_read": 0, "cache_read": 0, "written": 0, "zeroed": 0, "errors": 0}
        self.mnt = os.path.join(HOME, "FPGA")
        self.img = os.path.join(cache_dir, "store-cache.img")
        self.map = os.path.join(cache_dir, "store-cache.map")
        self.meta = os.path.join(cache_dir, "store-cache.json")

    def size(self):
        return self.files[1] * 512 if self.files else 0

    # ---- state
    def probe(self):
        """Ask the daemon whether the card has a file store, and the FPGA's start count; (re)open the local copy
        to match. Daemon trouble keeps an open store as it is (its I/O waits and retries)."""
        ok, st = self.d.ask("status", timeout=30)
        if not ok:
            self.state = f"not available: {st}"
            return
        mb = re.search(rb"\bboots=(\d+)", st)
        boots = int(mb.group(1)) if mb else None
        ok, p = self.d.ask("blk", "info", timeout=30)
        if not ok:
            if "unknown operation" in p:
                self.state = "the recorder daemon has no file-store support yet (it needs a restart)"
            else:
                self.state = f"not available: {p}"
            return
        m = re.search(rb"\bfiles=(\d+)\+(\d+)", p)
        with self.lock:
            if not m:
                self.state = ("this card has no file store yet (no second partition)" if b"files=none" in p
                              else "this firmware has no file store (v9+)")
                self._close(save=False)
                self.files = None
                return
            files = (int(m.group(1)), int(m.group(2)))
            if files != self.files or boots != self.boots:
                if self.files:
                    log(f"file store: {'the FPGA restarted' if files == self.files else 'the partition changed'}; "
                        "emptying the local copy")
                self._open(files, boots)
            self.state = "ready"

    def _open(self, files, boots):
        self._close(save=False)
        npages = (files[1] * 512 + PAGE - 1) // PAGE
        try:
            with open(self.meta) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            meta = {}
        keep = (meta.get("files") == list(files) and meta.get("boots") == boots and meta.get("clean")
                and os.path.exists(self.map) and os.path.getsize(self.map) == (npages + 7) // 8)
        self.cache = os.open(self.img, os.O_RDWR | os.O_CREAT, 0o600)
        if keep:
            with open(self.map, "rb") as f:
                self.valid = bytearray(f.read())
        else:
            os.ftruncate(self.cache, 0)                         # frees every block of an old copy
            self.valid = bytearray((npages + 7) // 8)
        os.ftruncate(self.cache, files[1] * 512)                # sparse
        self.held = sum(bin(b).count("1") for b in self.valid)
        self.files, self.boots = files, boots
        self._save_meta(clean=False)                            # until a clean stop, a crash empties the copy
        log(f"file store: {files[1] * 512 / 1e9:.1f} GB at card block {files[0]}; local copy "
            + (f"kept ({self.held * PAGE / 1e6:.1f} MB)" if keep else "started empty"))

    def _save_meta(self, clean):
        tmp = self.meta + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"files": list(self.files), "boots": self.boots, "clean": clean}, f)
        os.replace(tmp, self.meta)

    def _close(self, save):
        if self.cache is None:
            return
        if save:
            os.fsync(self.cache)
            with open(self.map + ".tmp", "wb") as f:
                f.write(self.valid)
            os.replace(self.map + ".tmp", self.map)
            self._save_meta(clean=True)
        os.close(self.cache)
        self.cache, self.valid, self.held = None, None, 0

    def shutdown(self):
        with self.lock:
            self._close(save=True)

    # ---- the local copy
    def _has(self, page):
        return self.valid[page >> 3] >> (page & 7) & 1

    def _mark(self, page, on):
        bit = 1 << (page & 7)
        if bool(self.valid[page >> 3] & bit) != on:
            self.valid[page >> 3] ^= bit
            self.held += 1 if on else -1

    def _empty_copy(self):
        os.ftruncate(self.cache, 0)
        os.ftruncate(self.cache, self.size())
        self.valid = bytearray(len(self.valid))
        self.held = 0

    # ---- daemon
    def _ask(self, arg, data=b""):
        t0, delay = time.monotonic(), 0.5
        while True:
            ok, p = self.d.ask("blk", arg, timeout=120, data=data)
            if ok:
                return p
            if PERMANENT.search(p) or time.monotonic() - t0 > STORE_WAIT:
                self.stats["errors"] += 1
                self.last_error = p
                log(f"file store: blk {arg.split()[0]} failed: {p}")
                raise FuseOSError(errno.EIO)
            time.sleep(delay)
            delay = min(delay * 2, 5.0)

    def _fetch(self, first, last):
        """Make pages first..last (inclusive) present in the local copy: missing runs come from the card."""
        if (self.held + last - first + 1) * PAGE > CACHE_CAP:
            log("file store: the local copy reached its cap; emptying it")
            self._empty_copy()
        page = first
        while page <= last:
            if self._has(page):
                page += 1
                continue
            run = page
            while run <= last and not self._has(run) and run - page < REQ_BLOCKS // 8:
                run += 1
            lba = page * 8
            n = min((run - page) * 8, self.files[1] - lba)
            data = self._ask(f"r {lba:x} {n}")
            if len(data) != n * 512:
                self.stats["errors"] += 1
                raise FuseOSError(errno.EIO)
            os.pwrite(self.cache, data, lba * 512)
            for q in range(page, run):
                self._mark(q, True)
            self.stats["card_read"] += len(data)
            page = run

    # ---- I/O
    def read(self, size, offset):
        with self.lock:
            if not self.files or self.cache is None:
                raise FuseOSError(errno.EIO)
            size = min(size, self.size() - offset)
            if size <= 0:
                return b""
            first, last = offset // PAGE, (offset + size - 1) // PAGE
            before = self.stats["card_read"]
            self._fetch(first, last)
            self.stats["cache_read"] += size - min(size, self.stats["card_read"] - before)
            return os.pread(self.cache, size, offset)

    def write(self, data, offset):
        with self.lock:
            if not self.files or self.cache is None:
                raise FuseOSError(errno.EIO)
            if offset < 0 or offset + len(data) > self.size():
                raise FuseOSError(errno.ENOSPC)
            if not data:
                return 0
            want = len(data)
            b0, b1 = offset // 512, (offset + len(data) + 511) // 512      # blocks [b0, b1)
            if (self.held + (b1 - b0) // 8 + 2) * PAGE > CACHE_CAP:
                log("file store: the local copy reached its cap; emptying it")
                self._empty_copy()
            if offset % 512 or (offset + len(data)) % 512:                 # partial edge blocks: read-modify-write
                if offset % 512:
                    self._fetch(b0 // 8, b0 // 8)
                if (offset + len(data)) % 512:
                    self._fetch((b1 - 1) // 8, (b1 - 1) // 8)
                buf = bytearray((b1 - b0) * 512)
                buf[:512] = os.pread(self.cache, 512, b0 * 512)
                buf[-512:] = os.pread(self.cache, 512, (b1 - 1) * 512)
                buf[offset - b0 * 512:offset - b0 * 512 + len(data)] = data
                data = bytes(buf)
            pages = range(b0 // 8, (b1 - 1) // 8 + 1)
            had = {q: self._has(q) for q in pages}
            for q in pages:                                     # a write that fails half-way leaves no stale page
                self._mark(q, False)
            i = 0
            nblocks = b1 - b0
            while i < nblocks:                                  # zero runs as 'blk z', the rest as 'blk w'
                lba = b0 + i
                zero = data[i * 512:(i + 1) * 512] == bytes(512)
                j = i + 1
                cap = Z_BLOCKS if zero else REQ_BLOCKS
                while j < nblocks and j - i < cap and (data[j * 512:(j + 1) * 512] == bytes(512)) == zero:
                    j += 1
                if zero:
                    self._ask(f"z {lba:x} {j - i}")
                    self.stats["zeroed"] += (j - i) * 512
                else:
                    self._ask(f"w {lba:x} {j - i}", data[i * 512:j * 512])
                    self.stats["written"] += (j - i) * 512
                i = j
            os.pwrite(self.cache, data, b0 * 512)
            for q in pages:                                     # whole pages, or pages held before, are current
                if had[q] or (q * 8 >= b0 and min(q * 8 + 8, self.files[1]) <= b1):
                    self._mark(q, True)
            self.mtime = time.time()
            return want

    def summary(self):
        if not self.files:
            return f"File store:       {self.state}"
        dev = find_loop(os.path.join(self.mnt, STORE))
        where = ""
        if dev:
            mp = mounted_at(dev)
            where = f"; attached as {dev}" + (f", mounted at {mp}" if mp else " (not mounted)")
        s = self.stats
        return (f"File store:       {self.size() / 1e9:.1f} GB at card block {self.files[0]} ({self.state}){where}\n"
                f"                  this run: read {s['card_read'] / 1e6:.2f} MB from the card, "
                f"{s['cache_read'] / 1e6:.2f} MB from the local copy ({self.held * PAGE / 1e6:.1f} MB held); "
                f"wrote {s['written'] / 1e6:.2f} MB, zeroed {s['zeroed'] / 1e6:.1f} MB; errors {s['errors']}"
                + (f" (last: {self.last_error})" if self.last_error else ""))


def ranges_len(ranges):
    return sum(b - a for a, b in ranges)


class FS(Operations):
    def __init__(self, daemon, ring, store):
        self.d, self.ring, self.store = daemon, ring, store
        self.live = {}                      # name -> (monotonic time, bytes)
        self.live_lock = threading.Lock()
        self.handles, self.next_fh, self.hlock = {}, 1, threading.Lock()
        self.t0 = time.time()

    # ---- content
    def readme(self):
        return (__doc__.split("\n\n", 1)[0] + "\n\n" + "\n".join(__doc__.split("Layout:\n", 1)[1].splitlines())
                + "\n\nThe local copy of the log is kept in " + self.ring.dir + ".\n").encode()

    def live_bytes(self, name):
        with self.live_lock:
            t, b = self.live.get(name, (-1e9, None))
            if b is not None and time.monotonic() - t < LIVE_TTL[name]:
                return b
        if name == "status.txt":
            b = self.status_text()
        elif name == "predictor/info.txt":
            ok, p = self.d.ask("nn", "info")
            b = (p.decode(errors="replace").strip() if ok else f"not available: {p}") + "\n"
            b = b.encode()
        else:
            ok, p = self.d.ask("nn", "get")
            b = p if ok else None
            if b is None:
                with self.live_lock:
                    old = self.live.get(name, (0, b""))[1]
                return old or b""
        with self.live_lock:
            self.live[name] = (time.monotonic(), b)
        return b

    def status_text(self):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        out = [f"Tang Nano 20K hang recorder, as of {now}", ""]
        ok, st = self.d.ask("status")
        if not ok:
            out += [f"Recorder: not available: {st}", ""]
        else:
            f = dict(kv.split("=", 1) for kv in st.decode(errors="replace").split()[1:] if "=" in kv)
            hz = int(f.get("hz", "60000000"))
            up = int(f.get("t", "0"), 16) / hz
            head, tail = int(f.get("head", "0"), 16), int(f.get("tail", "0"), 16)
            out += [f"Records stored:   {f.get('recs')}",
                    f"Log size:         {(head - tail) / 1e6:.1f} MB on the TF card (offsets {tail:#x}..{head:#x})",
                    f"FPGA run time:    {datetime.timedelta(seconds=int(up))} (its counter: keeps counting across firmware starts; time in reset or off isn't counted)",
                    f"Firmware starts:  {f.get('boots')}",
                    f"Predictor:        warnings {f.get('warns')}, last outputs nn={f.get('nn')}"
                    " (stall, swap, memdip, error)",
                    f"Incidents:        {f.get('inc')}", ""]
        for op, label in (("info", "Firmware"), ("led", "LED")):
            ok, p = self.d.ask(op)
            out.append(f"{label + ':':<18}{p.decode(errors='replace').strip() if ok else 'not available: ' + p}")
        out += ["", self.store.summary()]
        r = self.ring
        age = time.monotonic() - r.last_sync if r.last_sync else None
        out += ["", f"Local copy of the log: {r.size() / 1e6:.1f} MB, last synced "
                f"{'never' if age is None else '%d s ago' % age}"
                + (f" (last error: {r.last_error})" if r.last_error else "")]
        return ("\n".join(out) + "\n").encode()

    # ---- tree
    def node(self, path):
        """-> ("dir", names) | ("file", kind, data) | ("link", target) | None"""
        p = path.strip("/")
        r = self.ring
        if p == "":
            return ("dir", ["README.txt", "status.txt", "log", "predictor", "incidents", ".trackerignore"]
                    + ([STORE] if self.store.files else []))
        if p == STORE:
            return ("file", "store", None) if self.store.files else None
        if p == ".trackerignore":                                # keeps GNOME's file indexer out
            return ("file", "bytes", b"")
        if p == "README.txt":
            return ("file", "bytes", self.readme())
        if p in LIVE_TTL:
            return ("file", "live", p)
        if p == "predictor":
            return ("dir", ["info.txt", "live-image.tp"])
        if p == "incidents":
            return ("link", DUMPS)
        if p == "log":
            return ("dir", ["all.txt", "last-hour.txt", "last-day.txt", "by-day", "by-boot"])
        with r.lock:
            if p == "log/all.txt":
                return ("file", "ranges", [[0, r.indexed]])
            if p == "log/last-hour.txt":
                return ("file", "ranges", r.since(3600))
            if p == "log/last-day.txt":
                return ("file", "ranges", r.since(86400))
            if p == "log/by-day":
                return ("dir", [d + ".txt" for d in sorted(r.days)])
            if p == "log/by-boot":
                return ("dir", sorted(v["name"] for v in r.boots.values()))
            if p.startswith("log/by-day/") and p.endswith(".txt") and p[11:-4] in r.days:
                return ("file", "ranges", [list(x) for x in r.days[p[11:-4]]])
            if p.startswith("log/by-boot/"):
                for v in r.boots.values():
                    if v["name"] == p[12:]:
                        return ("file", "ranges", [list(x) for x in v["ranges"]])
        return None

    def getattr(self, path, fh=None):
        n = self.node(path)
        if n is None:
            raise FuseOSError(errno.ENOENT)
        now = time.time()
        a = {"st_uid": os.getuid(), "st_gid": os.getgid(), "st_atime": now, "st_ctime": self.t0, "st_mtime": now}
        if n[0] == "dir":
            a.update(st_mode=stat.S_IFDIR | 0o555, st_nlink=2, st_size=4096)
        elif n[0] == "link":
            a.update(st_mode=stat.S_IFLNK | 0o777, st_nlink=1, st_size=len(n[1]))
        else:
            kind, data = n[1], n[2]
            if kind == "store":
                a.update(st_mode=stat.S_IFREG | 0o600, st_nlink=1, st_size=self.store.size(),
                         st_mtime=self.store.mtime)
                return a
            if kind == "bytes":
                size = len(data)
            elif kind == "live":
                with self.live_lock:
                    size = len(self.live.get(data, (0, b"x" * 4096))[1]) or 4096
            else:
                size = ranges_len(data)
                if self.ring.last_wall and path.strip("/") != "README.txt":
                    a["st_mtime"] = self.ring.last_wall
            a.update(st_mode=stat.S_IFREG | 0o444, st_nlink=1, st_size=size)
        return a

    def readdir(self, path, fh):
        n = self.node(path)
        if n is None or n[0] != "dir":
            raise FuseOSError(errno.ENOTDIR)
        return [".", ".."] + n[1]

    def readlink(self, path):
        n = self.node(path)
        if n is None or n[0] != "link":
            raise FuseOSError(errno.EINVAL)
        return n[1]

    def open(self, path, fi):
        p = path.strip("/")
        if p == STORE and self.store.files:
            if fi.flags & (os.O_APPEND | os.O_TRUNC):         # 'cp x storage.img' must not empty the store
                raise FuseOSError(errno.EPERM)
            fi.direct_io = 1                                    # no second page cache under the loop device's
            with self.hlock:
                fh = self.next_fh
                self.next_fh += 1
                self.handles[fh] = ("store", None)
            fi.fh = fh
            return 0
        if fi.flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC):
            raise FuseOSError(errno.EROFS)
        if p.startswith("log/") and time.monotonic() - self.ring.last_sync > OPEN_SYNC_MIN:
            self.ring.sync()
        n = self.node(path)
        if n is None or n[0] != "file":
            raise FuseOSError(errno.ENOENT)
        kind, data = n[1], n[2]
        if kind == "live":
            data, kind = self.live_bytes(data), "bytes"
            fi.direct_io = 1                                    # size isn't known before the read
        with self.hlock:
            fh = self.next_fh
            self.next_fh += 1
            self.handles[fh] = (kind, data)
        fi.fh = fh
        return 0

    def read(self, path, size, offset, fi):
        kind, data = self.handles.get(fi.fh, (None, None))
        if kind == "bytes":
            return data[offset:offset + size]
        if kind == "ranges":
            return self.ring.read(data, size, offset)
        if kind == "store":
            return self.store.read(size, offset)
        raise FuseOSError(errno.EBADF)

    def write(self, path, data, offset, fi):
        if self.handles.get(fi.fh, (None,))[0] != "store":
            raise FuseOSError(errno.EROFS)
        return self.store.write(data, offset)

    def truncate(self, path, length, fh=None):
        if path.strip("/") == STORE and self.store.files:
            if length == self.store.size():
                return 0
            raise FuseOSError(errno.EPERM)                      # the partition's size is fixed
        raise FuseOSError(errno.EROFS)

    def fsync(self, path, datasync, fi):
        return 0                                                # writes reach the card before they return

    def flush(self, path, fi):
        return 0

    def utimens(self, path, times=None):
        if path.strip("/") == STORE and self.store.files:
            return 0
        raise FuseOSError(errno.EROFS)

    def destroy(self, path):
        self.store.shutdown()

    def release(self, path, fi):
        with self.hlock:
            self.handles.pop(fi.fh, None)
        return 0

    def statfs(self, path):
        return {"f_bsize": 4096, "f_frsize": 4096, "f_blocks": max(1, self.ring.size() // 4096), "f_bfree": 0,
                "f_bavail": 0, "f_files": 0, "f_ffree": 0, "f_namemax": 255}

    # everything else that would change the folder fails cleanly
    def _rofs(self, *a, **k):
        raise FuseOSError(errno.EROFS)
    create = unlink = mkdir = rmdir = rename = chmod = chown = symlink = link = mknod = _rofs


# ---- attach / detach / format (run as the user; the folder must be mounted)

def find_loop(img):
    """The loop device whose backing file is `img` (None: the default ~/FPGA/storage.img)."""
    img = img or os.path.join(HOME, "FPGA", STORE)
    for path in glob.glob("/sys/block/loop*/loop/backing_file"):
        try:
            if open(path).read().strip() == img:
                return "/dev/" + path.split("/")[3]
        except OSError:
            pass
    return None


def mounted_at(dev):
    with open("/proc/mounts") as f:
        for line in f:
            parts = line.split()
            if parts[0] == dev:
                return parts[1].replace("\\040", " ")
    return None


def udisks(*args):
    r = subprocess.run(["udisksctl", *args, "--no-user-interaction"], capture_output=True, text=True, timeout=60)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def allow_other_enabled():
    try:
        with open("/etc/fuse.conf") as f:
            return any(line.strip() == "user_allow_other" for line in f)
    except OSError:
        return False


def fuse_allows_others(mnt):
    with open("/proc/mounts") as f:
        for line in f:
            parts = line.split()
            if parts[1] == mnt:
                return "allow_other" in parts[3].split(",")
    return False


def attach(mnt, open_files=False, wait=0, quiet=False):
    """Loop-attach storage.img and mount it. quiet: when that isn't possible (no store, no step 315, no
    filesystem yet), say so and return; used at login, where it must not fail the folder's unit."""
    def give_up(msg):
        if quiet:
            print(f"fpgafs: not attaching the file store: {msg}")
            sys.exit(0)
        sys.exit(f"fpgafs: {msg}")
    img = os.path.join(mnt, STORE)
    t0 = time.monotonic()
    while not os.path.exists(img) and time.monotonic() - t0 < wait:  # the folder starts and asks the daemon first
        try:
            with open(os.path.join(mnt, "status.txt")) as f:
                line = next((l for l in f if l.startswith("File store:")), "")
            if line and "not checked yet" not in line and "not available" not in line:
                break                                           # it has asked: there is no store
        except OSError:
            pass
        time.sleep(2)
    if not os.path.exists(img):
        give_up(f"no {img}: the card has no file store yet, or the folder isn't mounted (see status.txt)")
    if not allow_other_enabled():
        give_up("fpgafs: udisks can't reach the image until /etc/fuse.conf allows it: run root step 315 "
                 "(sudo bash ~/alta-npu/root-steps/315-fuse-user-allow-other.sh), then restart the folder "
                 "(systemctl --user restart alta-fpgafs)")
    if os.path.ismount(mnt) and not fuse_allows_others(mnt):
        give_up("the folder was mounted before /etc/fuse.conf allowed it: systemctl --user restart alta-fpgafs")
    with open(img, "rb") as f:
        boot = f.read(512)
    if boot[510:512] != b"\x55\xaa":
        give_up("the store has no filesystem yet: run 'fpgafs.py format' first")
    dev = find_loop(img)
    if not dev:
        ok, out = udisks("loop-setup", "-f", img)
        m = re.search(r"(/dev/loop\d+)", out)
        if not ok or not m:
            sys.exit(f"fpgafs: loop-setup failed: {out}")
        dev = m.group(1)
    mp = None
    for _ in range(20):                                         # GNOME usually mounts it by itself
        mp = mounted_at(dev)
        if mp:
            break
        time.sleep(0.25)
    if not mp:
        ok, out = udisks("mount", "-b", dev)
        mp = mounted_at(dev)
        if not mp:
            sys.exit(f"fpgafs: {dev} is attached but didn't mount: {out}")
    print(f"file store attached as {dev}, mounted at {mp}")
    if open_files:
        subprocess.Popen(["gio", "open", mp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def detach(mnt, wait=20):
    img = os.path.join(mnt, STORE)
    dev = find_loop(img)
    if not dev:
        print("file store isn't attached")
        return True
    mp = mounted_at(dev)
    if mp:
        subprocess.run(["sync", "-f", mp], timeout=600)        # everything written reaches the card first
        t0 = time.monotonic()
        while True:
            ok, out = udisks("unmount", "-b", dev)
            if ok or not mounted_at(dev):
                break
            if time.monotonic() - t0 > wait:
                print(f"fpgafs: couldn't unmount {mp} (still in use?): {out}", file=sys.stderr)
                return False
            time.sleep(2)
    for _ in range(10):                                         # udisks marks loop devices it mounts
        if find_loop(img) != dev:                               # autoclear: the unmount detached it
            print(f"file store detached ({dev})")
            return True
        time.sleep(0.3)
    ok, out = udisks("loop-delete", "-b", dev)
    if not ok:
        print(f"fpgafs: loop-delete {dev}: {out}", file=sys.stderr)
        return False
    print(f"file store detached ({dev})")
    return True


def format_store(mnt, force=False, sock=None):
    img = os.path.join(mnt, STORE)
    if not os.path.exists(img):
        sys.exit(f"fpgafs: no {img}: the card has no file store yet, or the folder isn't mounted")
    if find_loop(img):
        sys.exit("fpgafs: the store is attached; detach it first")
    ok, p = Daemon(sock).ask("blk", "info")
    m = re.search(rb"\bfiles=(\d+)\+(\d+)", p) if ok else None
    if not m:
        sys.exit(f"fpgafs: the daemon reports no file store: {p}")
    with open(img, "rb") as f:
        head = f.read(65536)
    if any(head) and not force:
        what = "a filesystem" if head[510:512] == b"\x55\xaa" else "data"
        sys.exit(f"fpgafs: the store already holds {what}; 'format --force' erases it")
    cmd = ["/usr/sbin/mkfs.vfat", "-F", "32", "-s", "128", "-n", "FPGA", "-h", m.group(1).decode(), img]
    print("running: " + " ".join(cmd))
    t0 = time.monotonic()
    r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(f"fpgafs: mkfs.vfat failed ({r.returncode})")
    print(f"formatted in {time.monotonic() - t0:.0f} s: FAT32, 64 KiB clusters, label FPGA")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("attach", "detach", "format"):
        ap = argparse.ArgumentParser(prog="fpgafs.py " + sys.argv[1])
        ap.add_argument("--mount", default=os.path.join(HOME, "FPGA"), help="where the folder is (default ~/FPGA)")
        ap.add_argument("--sock", help="daemon socket (format only)")
        ap.add_argument("--force", action="store_true", help="format: erase whatever the store holds")
        ap.add_argument("--open", action="store_true", help="attach: open the store in Files afterwards")
        ap.add_argument("--wait", type=int, default=0, help="attach: wait up to this long for storage.img")
        ap.add_argument("--quiet", action="store_true", help="attach: exit 0 when attaching isn't possible")
        a = ap.parse_args(sys.argv[2:])
        mnt = os.path.abspath(a.mount)
        if sys.argv[1] == "attach":
            attach(mnt, a.open, a.wait, a.quiet)
        elif sys.argv[1] == "detach":
            sys.exit(0 if detach(mnt) else 1)
        else:
            format_store(mnt, a.force, a.sock)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("mountpoint")
    ap.add_argument("--sock", help="daemon socket (default: the user's, then the system unit's)")
    ap.add_argument("--cache", default=DEFAULT_CACHE, help=f"local copy of the log (default {DEFAULT_CACHE})")
    ap.add_argument("--seed", help="a full 'fpgarec.py dump --all' file to start the copy from")
    ap.add_argument("--sync", type=int, default=120, help="seconds between background syncs (default 120)")
    args = ap.parse_args()
    d = Daemon(args.sock)
    ring = Ring(d, args.cache, args.seed)
    store = Store(d, args.cache)
    store.mnt = os.path.abspath(args.mountpoint)

    def syncer():
        while True:
            for job in (store.probe, ring.sync):
                try:
                    job()
                except Exception as e:                          # keep the folder up whatever one sync does
                    ring.last_error = f"{job.__qualname__} failed: {e!r}"
                    log(ring.last_error)
            time.sleep(args.sync)

    threading.Thread(target=syncer, daemon=True).start()
    os.makedirs(args.mountpoint, exist_ok=True)
    extra = {"allow_other": True} if allow_other_enabled() else {}
    log(f"mounting at {args.mountpoint}" + (" (allow_other: udisks can reach storage.img)" if extra else
        " (no allow_other in /etc/fuse.conf: storage.img can't be attached)"))
    FUSE(FS(d, ring, store), args.mountpoint, foreground=True, raw_fi=True, nothreads=False, big_writes=True,
         max_write=131072, fsname="fpga-recorder", subtype="fpgafs", default_permissions=True, **extra)


if __name__ == "__main__":
    main()
