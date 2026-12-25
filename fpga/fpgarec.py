#!/usr/bin/env python3
"""fpgarec.py - Alta side of the Tang Nano 20K hang recorder (USB serial, protocol v2 in README.md).

  fpgarec.py daemon  [--period S]          own the port: heartbeat + telemetry record every S seconds, boot/stop
                                           marks; at start, saves the ring tail if the previous boot ended badly
  fpgarec.py status | time | gap S | mark TEXT... | clear --yes
  fpgarec.py dump [--bytes N] [--pretty] [-o FILE]
  fpgarec.py release [S] | resume         daemon lets go of the port for S seconds (default 600) / takes it back
  fpgarec.py nn info|on|off|save          the FPGA's stage-1 predictor (nn/SPEC.md)
  fpgarec.py nn load IMG | get IMG        upload / download its weights image (7264 bytes)
  fpgarec.py nn check VEC                 run test vectors through the FPGA's '!nn eval' (scratch predictor)

Commands find the daemon at $XDG_RUNTIME_DIR/alta-fpga-recorder.sock (started by hand or as a user unit) or at
/run/alta-fpga-recorder/recorder.sock (the system unit, root step 312).

Commands go through the daemon's socket; with --direct they open the port themselves (only if no other program
has it open). Test without hardware: python3 fake_fpga.py --link /tmp/x/fake --baud 115200, then --port /tmp/x/fake.

The link (BL616 bridge, measured by the FPGA session 2026-12-23): no flow control and a ~64-byte buffer, so lines
go out in paced chunks of <= 32 bytes; ~6 ms per request/reply; long streams lose bytes, so every line carries a
CRC-16, the FPGA answers every line, and the ring is read in CRC-32-checked blocks with retries.
"""
import argparse
import datetime
import fcntl
import os
import re
import select
import signal
import socket
import sys
import termios
import time
import zlib

HOME = os.path.expanduser("~")
DEFAULT_PORT = "/dev/tangnano20k"
DEFAULT_BAUD = 1000000     # chosen by the FPGA session 2026-12-23: bursts up to 16 KiB come back clean
DEFAULT_DUMPS = os.path.join(HOME, "Documents/AI_Projects/fpga-recorder/dumps")
RUNDIR = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/fpgarec-{os.getuid()}"
DEFAULT_SOCK = os.path.join(RUNDIR, "alta-fpga-recorder.sock")
SYSTEM_SOCK = "/run/alta-fpga-recorder/recorder.sock"    # the system unit's (root step 312): outlives logouts
RELEASE_MAX = 24 * 3600
def release_file(port):
    """Where a release of this port is kept: survives daemon restarts, gone after a reboot; one file per port, so
    a test daemon on a fake port never touches the real one's."""
    return "/dev/shm/alta-fpga-recorder" + re.sub(r"[^A-Za-z0-9]+", "_", port) + ".release"


def boottime():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def read_release(port, boot_id):
    """Seconds left of a release made by an earlier daemon process in this boot (0 if none)."""
    try:
        b, deadline = open(release_file(port)).read().split()
        left = float(deadline) - boottime()
        return left if b == boot_id and left > 0 else 0.0
    except (OSError, ValueError):
        return 0.0
CHUNK = 32                 # bytes per write: the BL616 holds ~64 and drops the rest
LINE_TIMEOUT = 1.0         # seconds to wait for a one-line reply
# BIOS boot-status lines worth keeping from input that is otherwise skipped or discarded: the FPGA session's slim BIOS
# prints "flashboot cycles: crc <n>, copy <n>" at every flash boot; the LiteX BIOS "Booting from ...", "BIOS CRC ...".
BOOT_TEXT = re.compile(rb"flashboot|serialboot|Booting|BIOS|Liftoff|Executing|[Ee]rror|[Ff]ail")
PROTO_LIKE = re.compile(rb"^(?:[IRMWX]|OK|ERR)(?: |$)| \*[0-9A-Fa-f]{4}$")   # protocol lines, even cut short
BOOT_TEXT_PER_MIN = 20     # at most this many boot-text log lines a minute


def log(msg):
    print(f"fpgarec: {msg}", file=sys.stderr, flush=True)


class ProtocolError(Exception):
    pass


class BlkError(ProtocolError):
    """A '!blk' refusal that a retry can't fix (ERR range, ERR off, an unknown command on older firmware)."""


# TF-card file store (firmware v9; README.md, "File store"). LBAs are relative to the card's second partition.
BLK_FW_MAX = 8             # blocks per firmware '!blk r' / '!blk w' (4 KiB)
BLK_Z_FW_MAX = 2048        # blocks per '!blk z' (the firmware may stop sooner and answer "OK <done>")
BLK_REQ_MAX = 64           # blocks per daemon 'blk r' / 'blk w' request (32 KiB: other clients wait ~1.2 s at most)
BLK_Z_REQ_MAX = 16384      # blocks per daemon 'blk z' request (8 MiB)
RAW_CHUNK = 48             # '!blk w' data: bytes per write, then shift time + RAW_GAP (bridge test 2026-12-25:
RAW_GAP = 0.00025          #   0 lost from 32 B + 2 ms down to 60 B + 0 ms; this leaves a margin, ~32 KB/s raw)


def crc16(data):
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout. crc16(b'123456789') == 0x29B1."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def seal(body):
    return body + b" *%04X\n" % crc16(body)


def unseal(line):
    body, sep, tail = line.rpartition(b" *")
    if not sep or len(tail) != 4:
        return None
    try:
        return body if int(tail, 16) == crc16(body) else None
    except ValueError:
        return None


def clean(text):
    return "".join(c if " " <= c <= "~" else "?" for c in text)[:200].encode()


# ---------------------------------------------------------------- serial port

def holders(path):
    """PIDs (of this user) that have the tty open, other than us."""
    real = os.path.realpath(path)
    pids = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.path.realpath(f"/proc/{pid}/fd/{fd}") == real:
                    pids.append(int(pid))
                    break
        except OSError:
            continue
    return pids


class Port:
    def __init__(self, path, baud, block=4096):
        others = holders(path)
        if others:
            raise OSError(f"{path} is already open in pid {', '.join(map(str, others))}; not sharing it")
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)        # later openers get EBUSY instead of stealing bytes
        except OSError:
            pass
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0                            # raw: no input/output processing, no echo
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL   # 8N1, no HUPCL
        a[4] = a[5] = getattr(termios, f"B{baud}")
        a[6][termios.VMIN] = 0
        a[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.baud = baud
        self.block = block
        self.rx = b""
        self.retries = 0                                  # total resends, for the log
        self.noise = 0                                    # non-protocol lines skipped (BIOS output after power-up)
        self.junk = b""                                  # unfinished unasked line, carried between drains
        self.boot_logged, self.boot_minute = 0, 0.0

    def close(self):
        for op in (lambda: fcntl.ioctl(self.fd, termios.TIOCNXCL), lambda: os.close(self.fd)):
            try:
                op()
            except OSError:
                pass

    # -- raw I/O

    def _write_all(self, data):
        view = memoryview(data)
        deadline = time.monotonic() + 2
        while view:
            if time.monotonic() > deadline:
                raise ProtocolError("write timed out")
            select.select([], [self.fd], [], 0.2)
            try:
                view = view[os.write(self.fd, view):]
            except BlockingIOError:
                pass

    def write_line(self, body):
        """Send one sealed line in paced chunks, so the BL616's buffer never overflows."""
        data = seal(body)
        for i in range(0, len(data), CHUNK):
            piece = data[i:i + CHUNK]
            self._write_all(piece)
            termios.tcdrain(self.fd)                      # handed to the bridge
            time.sleep(len(piece) * 10 / self.baud + 0.002)   # and shifted out of it

    def _fill(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise ProtocolError("no reply in time")
        r, _, _ = select.select([self.fd], [], [], left)
        if r:
            try:
                data = os.read(self.fd, 65536)
            except BlockingIOError:
                return
            if not data:
                raise OSError("port closed")
            self.rx += data

    def read_line(self, deadline):
        while b"\n" not in self.rx:
            self._fill(deadline)
        line, self.rx = self.rx.split(b"\n", 1)
        return line.rstrip(b"\r")

    def read_sealed(self, deadline):
        """The next protocol line's body. Lines with no " *XXXX" seal at all are not protocol (the LiteX BIOS banner
        and memtest the FPGA prints for ~3 s after a power-up): skipped. A seal with a wrong CRC is a garbled reply:
        ProtocolError, so the caller retries."""
        while True:
            line = self.read_line(deadline)
            body = unseal(line)
            if body is not None:
                return body
            if re.search(rb" \*[0-9A-Fa-f]{4}$", line):
                raise ProtocolError(f"bad CRC on reply {line[:60]!r}")
            self.noise += 1
            self.note_line(line)
            if self.noise in (1, 10, 100) or self.noise % 1000 == 0:
                log(f"skipped {self.noise} non-protocol line(s) from the FPGA so far, e.g. {line[:60]!r}")

    def read_exact(self, n, deadline):
        while len(self.rx) < n:
            self._fill(deadline)
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def note_line(self, line):
        """Log an unsealed line from the FPGA if it is boot-status text (BOOT_TEXT), at most BOOT_TEXT_PER_MIN a minute.
        Protocol lines (sealed, or starting like one when a garble cut the seal off) are never logged here."""
        line = line.rstrip(b"\r")
        if not BOOT_TEXT.search(line) or PROTO_LIKE.search(line):
            return
        now = time.monotonic()
        if now - self.boot_minute >= 60:
            self.boot_minute, self.boot_logged = now, 0
        self.boot_logged += 1
        if self.boot_logged <= BOOT_TEXT_PER_MIN:
            log("FPGA boot text: " + line[:120].decode("ascii", "replace"))

    def note_unasked(self, data):
        """Pass the complete lines of discarded input to note_line; keep an unfinished one for the next call."""
        *lines, rest = (self.junk + data).split(b"\n")
        self.junk = rest[-512:]
        for line in lines:
            self.note_line(line)

    def drain(self, settle=0.0):
        """Discard unread input (after a failed exchange, wait `settle` s for the rest of it). Returns the count.
        Boot-status lines in it are logged first (note_unasked): a power-up or JTAG reset usually lands here."""
        n = len(self.rx)
        self.note_unasked(self.rx)
        self.rx = b""
        end = time.monotonic() + settle
        while True:
            r, _, _ = select.select([self.fd], [], [], max(0.0, end - time.monotonic()))
            if not r:
                return n
            try:
                data = os.read(self.fd, 65536)
            except BlockingIOError:
                return n
            if not data:
                raise OSError("port closed")
            n += len(data)
            self.note_unasked(data)

    # -- exchanges

    def request(self, body, want, tries=3, budget=5.0):
        """Send a line, return the reply body that starts with `want` (or an ERR other than crc). Retries on a
        bad CRC either way and on timeouts: at least `tries` times, and on until `budget` seconds have passed."""
        last = None
        t0 = time.monotonic()
        attempt = -1
        while True:
            attempt += 1
            if attempt >= tries and time.monotonic() - t0 > budget:
                break
            stray = self.drain(0.02 if attempt else 0.0)
            if stray and not attempt:
                log(f"discarded {stray} unasked bytes from the FPGA")
            if attempt:
                self.retries += 1
            self.write_line(body)
            deadline = time.monotonic() + LINE_TIMEOUT
            try:
                while True:
                    reply = self.read_sealed(deadline)
                    if reply.startswith(want):
                        return reply
                    if reply == b"ERR crc":
                        raise ProtocolError("the FPGA got a garbled line")
                    if reply.startswith(b"ERR"):
                        return reply
                    log(f"ignored reply {reply[:60]!r} while waiting for {want.decode()!r}")
            except ProtocolError as e:
                last = e
        raise ProtocolError(f"{body[:20]!r}: {last} (after {attempt} tries)")

    def status(self):
        reply = self.request(b"!status", b"S ")
        if not reply.startswith(b"S "):
            raise ProtocolError(f"status: {reply.decode(errors='replace')}")
        return dict(kv.split("=", 1) for kv in reply[2:].decode().split() if "=" in kv)

    def read_block(self, start, n, tries=5):
        last = None
        for attempt in range(tries):
            if attempt:
                self.retries += 1
                self.drain(0.05)
            self.write_line(b"!read %x %d" % (start, n))
            try:
                head = self.read_sealed(time.monotonic() + LINE_TIMEOUT)
                if head == b"ERR crc":
                    raise ProtocolError("the FPGA got a garbled line")   # retried
                if head.startswith(b"ERR"):
                    raise ProtocolError(head.decode(errors="replace"))   # range errors don't get better
                m = re.match(rb"^B ([0-9a-fA-F]+) (\d+)$", head)
                if not m or int(m.group(1), 16) != start:
                    raise ProtocolError(f"bad block header {head[:60]!r}")
                got = int(m.group(2))
                deadline = time.monotonic() + 0.5 + got * 10 / self.baud * 2
                data = self.read_exact(got, deadline)
                end = self.read_sealed(deadline)
                if end != b"C %08x" % zlib.crc32(data):
                    raise ProtocolError("block CRC mismatch")
                return data
            except ProtocolError as e:
                if str(e).startswith("ERR"):
                    raise
                last = e
        raise ProtocolError(f"block at {start:x}: {last} (after {tries} tries)")

    # -- file store (firmware v9)

    def write_raw(self, data):
        """'!blk w' data: paced like write_line, closer together; its CRC and a retry catch a drop."""
        for i in range(0, len(data), RAW_CHUNK):
            piece = data[i:i + RAW_CHUNK]
            self._write_all(piece)
            termios.tcdrain(self.fd)
            time.sleep(len(piece) * 10 / self.baud + RAW_GAP)

    def blk_read(self, lba, n, tries=5):
        """n <= BLK_FW_MAX blocks from the file store."""
        last = None
        for attempt in range(tries):
            if attempt:
                self.retries += 1
                self.drain(0.05)
            self.write_line(b"!blk r %x %d" % (lba, n))
            try:
                head = self.read_sealed(time.monotonic() + LINE_TIMEOUT)
                if head == b"ERR crc":
                    raise ProtocolError("the FPGA got a garbled line")
                if head.startswith(b"ERR"):
                    raise BlkError(f"blk r {lba:x} {n}: {head.decode(errors='replace')}")
                m = re.match(rb"^B ([0-9a-fA-F]+) (\d+)$", head)
                if not m or int(m.group(1), 16) != lba or int(m.group(2)) != n * 512:
                    raise ProtocolError(f"bad blk header {head[:60]!r}")
                deadline = time.monotonic() + 0.5 + n * 512 * 10 / self.baud * 2
                data = self.read_exact(n * 512, deadline)
                if self.read_sealed(deadline) != b"C %08x" % zlib.crc32(data):
                    raise ProtocolError("blk data CRC mismatch")
                return data
            except BlkError:
                raise
            except ProtocolError as e:
                last = e
        raise ProtocolError(f"blk r {lba:x} {n}: {last} (after {tries} tries)")

    def blk_write(self, lba, data, tries=5):
        """len(data) = n*512, n <= BLK_FW_MAX: header, GO, the raw bytes, OK. When a GO or the final reply goes
        missing the firmware may still be inside the write, so the retry first waits out its 1 s byte timeout."""
        n = len(data) // 512
        assert 1 <= n <= BLK_FW_MAX and len(data) == n * 512
        crc = zlib.crc32(data)
        last, settle = None, 0.0
        for attempt in range(tries):
            if attempt:
                self.retries += 1
            self.drain(settle)
            settle = 1.2                            # unless a reply below says the firmware is back in line mode
            self.write_line(b"!blk w %x %d %08x" % (lba, n, crc))
            try:
                reply = self.read_sealed(time.monotonic() + LINE_TIMEOUT)
                if reply == b"ERR crc":
                    settle = 0.05
                    raise ProtocolError("the FPGA got a garbled header")
                if reply.startswith(b"ERR"):
                    raise BlkError(f"blk w {lba:x} {n}: {reply.decode(errors='replace')}")
                if reply != b"GO":
                    raise ProtocolError(f"wanted GO, got {reply[:40]!r}")
                self.write_raw(data)
                reply = self.read_sealed(time.monotonic() + 2.0)     # + the card's write time
                if reply == b"OK":
                    return
                if reply in (b"ERR crc", b"ERR timeout"):
                    settle = 0.05
                    raise ProtocolError(f"data {reply.decode()}")
                raise BlkError(f"blk w {lba:x} {n}: {reply.decode(errors='replace')}")
            except BlkError:
                raise
            except ProtocolError as e:
                last = e
        raise ProtocolError(f"blk w {lba:x} {n}: {last} (after {tries} tries)")

    def blk_zero(self, lba, n, tick=None):
        """Zero n blocks, BLK_Z_FW_MAX at a time; "OK <done>" means the firmware stopped early: go on from there."""
        while n > 0:
            k = min(n, BLK_Z_FW_MAX)
            reply = self.request(b"!blk z %x %d" % (lba, k), b"OK")
            m = re.fullmatch(rb"OK(?: (\d+))?", reply)
            if not m:
                raise BlkError(f"blk z {lba:x} {k}: {reply.decode(errors='replace')}")
            done = int(m.group(1)) if m.group(1) else k
            if not 0 < done <= k:
                raise ProtocolError(f"blk z {lba:x} {k}: bad count in {reply!r}")
            lba, n = lba + done, n - done
            if tick and n:
                tick()

    def tail(self, nbytes=0, tick=None):
        """The newest nbytes of the ring (0 = all it holds), whole lines only. -> (bytes, status)."""
        st = self.status()
        head, tail, size = int(st["head"], 16), int(st["tail"], 16), int(st["size"])
        start = tail if not nbytes else max(tail, head - nbytes)
        # Is start on a line boundary? Past the tail: read one byte earlier and look for "\n". At the tail: only a
        # ring that has wrapped (tail == head - size) can begin mid-line; a fresh or cleared ring begins clean.
        lead = 1 if start > tail else 0
        out, pos = bytearray(), start - lead
        # adaptive: halve the block on a failure (down to 32 bytes), double it after 8 good ones;
        # give up only after 20 s without progress
        blk, good, progress = self.block, 0, time.monotonic()
        while pos < head:
            try:
                if tick:
                    tick()                       # keep R records flowing: a long read must not look like a stall
                data = self.read_block(pos, min(blk, head - pos), tries=3)
            except ProtocolError as e:
                if str(e).startswith("ERR") or time.monotonic() - progress > 20:
                    raise
                blk, good = max(32, blk // 2), 0
                continue
            if not data:
                break
            out += data
            pos += len(data)
            progress = time.monotonic()
            good += 1
            if good >= 8 and blk < self.block:
                blk, good = min(self.block, blk * 2), 0
        if lead:
            out = out[1:] if out[:1] == b"\n" else (out.split(b"\n", 1)[1] if b"\n" in out else bytearray())
        elif start == head - size and start > 0:
            out = out.split(b"\n", 1)[1] if b"\n" in out else bytearray()
        return bytes(out), st


SEND_PIECE = 256 * 1024     # daemon -> client reply pieces, with a tick between them
NN_IMG_SIZE = 7264          # nn/SPEC.md: TP01 image
NN_CHUNK = 512              # bytes per '!nn put' / '!nn get' line (the firmware takes up to 1024; 512 keeps the
                            # record spacing under the predictor's 1150 ms "late" mark during an upload)


def nn_load(port, path, tick=None):
    img = open(path, "rb").read()
    if len(img) != NN_IMG_SIZE or img[:4] != b"TP01":
        raise ProtocolError(f"{path}: not a {NN_IMG_SIZE}-byte TP01 image")
    for body, want in [(b"!nn begin %d" % len(img), b"OK")]:
        reply = port.request(body, want)
        if reply != b"OK":
            raise ProtocolError(f"begin: {reply.decode(errors='replace')}")
    crc = zlib.crc32(img)
    try:
        for off in range(0, len(img), NN_CHUNK):
            if tick:
                tick()
            reply = port.request(b"!nn put %x %s" % (off, img[off:off + NN_CHUNK].hex().encode()), b"OK")
            if reply != b"OK":
                raise ProtocolError(f"put at {off:#x}: {reply.decode(errors='replace')}")
        reply = port.request(b"!nn commit %08x" % crc, b"OK", tries=1, budget=0)     # once: not idempotent
        if reply != b"OK":
            raise ProtocolError(f"commit: {reply.decode(errors='replace')}")
    except ProtocolError:
        nn_abort(port)                   # a failed upload stays open (and blocks '!nn get') until closed
        raise
    back = nn_get(port, tick)
    return b"loaded %d bytes, crc32 %08x; read back: %s" % (len(img), crc, b"identical" if back == img else
                                                           b"differs (records may have trained it since the commit)")


def nn_abort(port):
    """Close an open '!nn begin' upload: firmware v6 answers OK whether or not one is open. Older firmware answers
    ERR to the unknown op, and there only a good commit or a firmware restart closes an upload. -> True if closed.
    Best effort: a link failure here is swallowed, so the error that led to the abort is the one reported."""
    try:
        return port.request(b"!nn abort", b"OK") == b"OK"
    except ProtocolError as e:
        log(f"nn abort: {e}")
        return False


def nn_get(port, tick=None):
    """Download the live image. Firmware v4's '!nn get' reads the live predictor, so an R record trained between
    two chunks would tear the copy (seen 2026-12-24: 3 bytes from the next step). No R record is sent while the
    chunks are read (the whole get takes ~0.3 s), and the copy is checked at the end:
    v5 serves every chunk from a snapshot taken at offset 0, and '!nn get crc' gives that snapshot's CRC-32;
    v4 doesn't know 'get crc', so the header is read again: a changed trained count means something else stepped
    the predictor. Either way a bad copy starts the get over. 'ERR busy' (v5+: an upload is open) is met with
    '!nn abort' (v6+) and one retry."""
    def chunk_at(off, n):
        reply = port.request(b"!nn get %x %d" % (off, n), b"I ")
        if reply == b"ERR busy":         # an upload was left open (e.g. a load cut off by a daemon restart)
            if not nn_abort(port):
                raise ProtocolError("get: ERR busy: an '!nn begin' upload is open and this firmware has no "
                                    "'!nn abort' (v6+); a good commit or a firmware restart closes it")
            log("nn get: closed an upload that was left open (!nn abort)")
            reply = port.request(b"!nn get %x %d" % (off, n), b"I ")
        if not reply.startswith(b"I "):
            raise ProtocolError(f"get at {off:#x}: {reply.decode(errors='replace')}")
        chunk = bytes.fromhex(reply[2:].decode())
        if len(chunk) != n:
            raise ProtocolError(f"get at {off:#x}: {len(chunk)} bytes, wanted {n}")
        return chunk

    for _ in range(3):
        if tick:
            tick()                       # a record that is due goes now, before the first chunk
        out = bytearray()
        for off in range(0, NN_IMG_SIZE, NN_CHUNK):
            out += chunk_at(off, min(NN_CHUNK, NN_IMG_SIZE - off))
        reply = port.request(b"!nn get crc", b"I crc=")
        m = re.match(rb"I crc=([0-9a-f]{8}) ", reply)
        if m:                            # v5: the snapshot's own CRC
            if int(m.group(1), 16) == zlib.crc32(out):
                return bytes(out)
        elif chunk_at(0, 16) == bytes(out[:16]):
            return bytes(out)
    raise ProtocolError("the predictor kept learning during the download; try again")


def nn_check(port, path, tick=None):
    """Run a tpred test-vector file through '!nn eval' on the FPGA's scratch predictor. Steps are numbered
    ('!nn eval #<n> ...'): the firmware answers a resend of the same step from its cache, so retries are safe."""
    reply = port.request(b"!nn eval reset", b"OK")
    if reply != b"OK":
        raise ProtocolError(f"eval reset: {reply.decode(errors='replace')}")
    total = bad = step = 0
    first_bad = []
    t0 = time.monotonic()
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        if tick:
            tick()
        total += 1
        if line == "B":
            body, exp, want = b"!nn eval stop", "OK", b"OK"
        else:
            want = b"I "
            cmd, _, exp = line.partition(" => ")
            if cmd == "Z":
                body = b"!nn eval crc"
            else:
                step += 1
                body = b"!nn eval #%d %s" % (step, cmd[2:].encode())
        got = port.request(body, want).decode(errors="replace")      # a want prefix, so ERR crc is retried
        if got != exp:
            bad += 1
            if len(first_bad) < 5:
                first_bad.append(f"  {line[:90]}\n    got {got}")
    took = time.monotonic() - t0
    return (f"{total} vectors, {bad} mismatches, {took:.0f} s" + ("\n" + "\n".join(first_bad) if first_bad else "")).encode()


LED_ARG = re.compile(r"auto|[0-9a-f]{6} (?:[1-9]\d{0,2}|[1-2]\d{3}|3[0-5]\d\d|3600)")
LED_NAMES = {"red": "ff0000", "green": "00ff00", "blue": "0000ff", "cyan": "00ffff", "magenta": "ff00ff",
             "yellow": "ffc000", "orange": "ff6000", "purple": "8000ff", "white": "ffffff", "off": "000000"}


def blk_write_size(arg):
    """Bytes a 'blk w <lba> <n>' request carries after its line (None if the line is malformed)."""
    parts = arg.split()
    if len(parts) == 3 and parts[0] == "w" and parts[2].isdigit() and 1 <= int(parts[2]) <= BLK_REQ_MAX:
        return int(parts[2]) * 512
    return None


def blk_op(port, arg, data=b"", tick=None):
    """'blk info' -> the '!cardinfo' line (files=<start>+<count> or files=none); 'blk r <lba> <n>' -> n*512 bytes;
    'blk w <lba> <n>' + n*512 bytes -> OK (all-zero 4 KiB pieces go as '!blk z'); 'blk z <lba> <n>' -> OK."""
    parts = arg.split()
    if parts == ["info"]:
        reply = port.request(b"!cardinfo", b"I ")
        if not reply.startswith(b"I "):
            raise ProtocolError(reply.decode(errors="replace"))
        return reply
    try:
        sub, lba, n = parts[0], int(parts[1], 16), int(parts[2])
        if len(parts) != 3 or sub not in ("r", "w", "z") or lba < 0:
            raise ValueError
    except (IndexError, ValueError):
        raise ProtocolError("blk needs info, or r|w|z <lba hex> <blocks>") from None
    cap = BLK_Z_REQ_MAX if sub == "z" else BLK_REQ_MAX
    if not 1 <= n <= cap:
        raise ProtocolError(f"blk {sub}: 1-{cap} blocks per request")
    if sub == "z":
        port.blk_zero(lba, n, tick)
        return b"OK"
    # A 4 KiB piece that keeps failing (a lossy link loses some byte of most 4 KiB transfers) goes on as single
    # blocks: each has its own tries, and a 512-byte transfer is 8x less likely to be hit.
    if sub == "r":
        out = []
        for i in range(0, n, BLK_FW_MAX):
            k = min(BLK_FW_MAX, n - i)
            try:
                out.append(port.blk_read(lba + i, k, tries=3))
            except BlkError:
                raise
            except ProtocolError:
                if k == 1:
                    raise
                out.extend(port.blk_read(lba + i + j, 1) for j in range(k))
            if tick:
                tick()
        return b"".join(out)
    if len(data) != n * 512:
        raise ProtocolError(f"blk w: {n} blocks need {n * 512} bytes of data, got {len(data)}")
    for i in range(0, n, BLK_FW_MAX):
        k = min(BLK_FW_MAX, n - i)
        piece = data[i * 512:(i + k) * 512]
        if piece == bytes(len(piece)):
            port.blk_zero(lba + i, k)
        else:
            try:
                port.blk_write(lba + i, piece, tries=3)
            except BlkError:
                raise
            except ProtocolError:
                if k == 1:
                    raise
                for j in range(k):
                    block = piece[j * 512:(j + 1) * 512]
                    if block == bytes(512):
                        port.blk_zero(lba + i + j, 1)
                    else:
                        port.blk_write(lba + i + j, block)
        if tick:
            tick()
    return b"OK"


def run_op(port, op, arg, tick=None, data=b""):
    """One user-level operation on an open port -> reply payload (bytes). Raises ProtocolError.
    tick, if given, is called between the lines of long operations so the daemon's records keep flowing.
    data: what the client sent after its line (only 'blk w' takes any)."""
    if op == "status":
        return port.request(b"!status", b"S ")
    if op == "time":
        return port.request(b"!time", b"T ")
    if op in ("mark", "gap", "clear"):
        if op == "mark":
            body = b"!mark " + clean(arg)
        elif op == "gap":
            body = b"!gap %d" % int(arg or 0)
        else:
            body = b"!clear"
        reply = port.request(body, b"OK")
        if reply != b"OK":
            raise ProtocolError(reply.decode(errors="replace"))
        return reply
    if op == "tail":
        return port.tail(int(arg or 0), tick)[0]
    if op == "info":
        return port.request(b"!info", b"I ")
    if op == "led":                                         # firmware v7+ (README.md, "RGB status LED")
        if arg == "":                                       # bare '!led': state, shown colour, load, host time
            reply = port.request(b"!led", b"I ")
            if not reply.startswith(b"I "):
                raise ProtocolError("this firmware has no '!led' (v7+)" if reply == b"ERR unknown command"
                                    else reply.decode(errors="replace"))
            return reply
        if not LED_ARG.fullmatch(arg):
            raise ProtocolError("led needs 'auto' or '<rrggbb> <seconds 1-3600>'")
        reply = port.request(b"!led " + arg.encode(), b"OK")
        if reply == b"ERR unknown command":
            raise ProtocolError("this firmware has no '!led' (v7+)")
        if reply != b"OK":
            raise ProtocolError(reply.decode(errors="replace"))
        return reply
    if op == "nn":
        sub, _, rest = arg.partition(" ")
        if sub == "info":
            return port.request(b"!nn info", b"I ")
        if sub in ("on", "off", "save", "abort"):              # abort: firmware v6+
            reply = port.request(b"!nn " + sub.encode(), b"OK")
            if reply != b"OK":
                raise ProtocolError(reply.decode(errors="replace"))
            return reply
        if sub == "load":
            return nn_load(port, rest, tick)
        if sub == "get":
            return nn_get(port, tick)
        if sub == "check":
            return nn_check(port, rest, tick)
        raise ProtocolError(f"unknown nn operation {sub!r}")
    if op == "blk":                                         # firmware v9 file store
        return blk_op(port, arg, data, tick)
    raise ProtocolError(f"unknown operation {op!r}")


# ---------------------------------------------------------------- telemetry

def read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


class Telemetry:
    def __init__(self, boot_id=None):
        self.boot_id = boot_id or read("/proc/sys/kernel/random/boot_id").strip().replace("-", "")[:8] or "unknown"
        self.seq = 0
        self.prev_cpu = self._cpu()
        self.prev_irq = self._irqs()
        self.prev_t = time.monotonic()
        self.thermal = None
        self.gpufreq = None           # Mali devfreq cur_freq (Hz)
        base = "/sys/class/devfreq"
        for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if d.endswith(".gpu"):
                self.gpufreq = f"{base}/{d}/cur_freq"
        self.kmsg = None              # new kernel log records since start: err-or-worse and GPU trouble counts
        try:
            self.kmsg = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
            os.lseek(self.kmsg, 0, os.SEEK_END)
        except OSError:
            self.kmsg = None
        base = "/sys/class/thermal"
        for z in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if read(f"{base}/{z}/type").strip() == "cpu-thermal":
                self.thermal = f"{base}/{z}/temp"

    @staticmethod
    def _cpu():
        f = read("/proc/stat").split("\n", 1)[0].split()[1:]
        v = [int(x) for x in f] if f else [0, 0, 0, 0]
        return sum(v), v[3] + (v[4] if len(v) > 4 else 0)

    @staticmethod
    def _irqs():
        out = {"npu": 0, "gpu": 0}
        lines = read("/proc/interrupts").splitlines()
        if not lines:
            return out
        ncpu = len(lines[0].split())
        for line in lines[1:]:
            p = line.split()
            name = p[-1] if p else ""
            key = "npu" if name.endswith(".npu") else "gpu" if name == "panfrost-job" else None
            if key:
                out[key] += sum(int(x) for x in p[1:1 + ncpu] if x.isdigit())
        return out

    GPU_TROUBLE = re.compile(rb"(panfrost|mali).*(fault|timeout|timed out|reset|hang|error)", re.I)

    def _kmsg_counts(self):
        """(kernel records at err or worse, GPU fault/timeout/reset records) since the last call."""
        kerr = gerr = 0
        if self.kmsg is None:
            return kerr, gerr
        for _ in range(2000):
            try:
                rec = os.read(self.kmsg, 8192)
            except BlockingIOError:
                break
            except BrokenPipeError:          # records were overwritten before we read them: carry on
                continue
            except OSError:
                break
            head, _, msg = rec.partition(b";")
            pri = head.split(b",", 1)[0]
            if pri.isdigit() and int(pri) & 7 <= 3:
                kerr += 1
            if self.GPU_TROUBLE.search(msg.split(b"\n", 1)[0]):
                gerr += 1
        return kerr, gerr

    def ident(self):
        up = float(read("/proc/uptime", "0 0").split()[0])
        return f"b={self.boot_id} up={up:.1f} wall={int(time.time())}"

    def record(self):
        now = time.monotonic()
        dt = max(now - self.prev_t, 1e-3)
        tot, idle = self._cpu()
        dtot, didle = tot - self.prev_cpu[0], idle - self.prev_cpu[1]
        cpu = 100.0 * (1 - didle / dtot) if dtot > 0 else 0.0
        irq = self._irqs()
        npu = (irq["npu"] - self.prev_irq["npu"]) / dt
        gpu = (irq["gpu"] - self.prev_irq["gpu"]) / dt
        self.prev_cpu, self.prev_irq, self.prev_t = (tot, idle), irq, now
        mi = {}
        for line in read("/proc/meminfo").splitlines():
            k, _, v = line.partition(":")
            if v.strip():
                mi[k] = int(v.split()[0]) // 1024
        swp = mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)
        ld = read("/proc/loadavg", "0").split()[0]
        temp = ""
        if self.thermal:
            t = read(self.thermal).strip()
            temp = f" tC={int(t) / 1000:.1f}" if t.lstrip("-").isdigit() else ""
        gf = read(self.gpufreq).strip() if self.gpufreq else ""
        gf = f" gf={int(gf) // 1000000}" if gf.isdigit() else ""
        kerr, gerr = self._kmsg_counts()
        self.seq += 1
        return (f"seq={self.seq} {self.ident()} mem={mi.get('MemAvailable', 0)} swp={swp} ld={ld} "
                f"cpu={cpu:.0f}{temp} npu={npu:.0f} gpu={gpu:.0f} cma={mi.get('CmaFree', 0)}{gf} "
                f"kerr={kerr} gerr={gerr}")[:200]


# ---------------------------------------------------------------- daemon

def parse_entries(body):
    """Ring bytes -> list of (counter, type, text)."""
    out = []
    for raw in body.split(b"\n"):
        m = re.match(rb"^([0-9a-fA-F]+) ([RMIXW]) ?(.*)$", raw)
        if m:
            out.append((int(m.group(1), 16), m.group(2).decode(), m.group(3).decode("ascii", "replace")))
    return out


def check_previous(entries):
    """Ring tail -> (verdict, boot id of the last session). verdict: empty | clean | unclean | incident.

    The last session runs from its start mark (M boot / M restart) to the end of the tail. If it started so long
    ago that its start mark is outside the tail, the whole tail counts and the boot id comes from its records.
    Gaps after an M stop don't count until the next record: older firmware logs one 10 s after a clean stop
    (the Alta was rebooting), and 'release' writes a stop too while someone else has the port. The session
    ended clean if its last word is an M stop. Gaps before an "M saved" mark were already saved."""
    if not entries:
        return "empty", None
    last = None
    for i, (_, kind, text) in enumerate(entries):
        if kind == "M" and text.startswith(("boot ", "restart ")):
            last = i
    scope = entries[last + 1:] if last is not None else entries
    boot = None
    for _, kind, text in ([entries[last]] if last is not None else []) + [e for e in reversed(scope) if e[1] == "R"][:1]:
        m = re.search(r"\bb=(\w+)", text)
        if m:
            boot = m.group(1)
            break
    if last is None and boot is None:
        return "empty", None                     # only the FPGA's own entries: no daemon session to judge
    stopped = bad = False
    for _, kind, text in scope:
        if kind == "R":
            stopped = False
        elif kind == "M" and (text == "stop" or text.startswith("stop ")):
            stopped = True
        elif kind == "M" and text.startswith("saved "):
            bad = False
        elif kind == "I" and text.startswith("gap") and not stopped:
            bad = True
    if bad:
        return "incident", boot
    return ("clean" if stopped else "unclean"), boot


class Daemon:
    def __init__(self, args):
        self.args = args
        self.tel = Telemetry(args.boot_id)
        self.port = None
        self.connected = False
        self.ever_connected = False
        self.last_status = None
        self.next_try = 0.0
        self.fails = 0
        self.running = True
        self._last_err = None
        self.inc_seen = None          # the FPGA's incident count we have already handled
        self.last_ok = None           # monotonic time of the last stored record
        self.next_poll = 0.0
        self.released_until = 0.0     # 'release': leave the port alone until then (also across daemon restarts)
        left = read_release(args.port, self.tel.boot_id)
        if left:
            self.released_until = time.monotonic() + left
            log(f"a release made before this daemon started is still on: leaving the port alone for {left:.0f} s")
        self.next_rec = 0.0
        self.in_tick = False          # no incident polling from inside a tick (it may be inside a long read)
        self.warns_seen = None        # the predictor's warning count we have already logged
        os.makedirs(os.path.dirname(args.sock), mode=0o700, exist_ok=True)
        try:
            os.unlink(args.sock)
        except FileNotFoundError:
            pass
        self.lsock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.lsock.bind(args.sock)
        os.chmod(args.sock, 0o600)
        self.lsock.listen(4)
        self.lsock.setblocking(False)

    def drop_port(self, why, retry_in=2):
        if self.port:
            log(f"dropping the port: {why}")
            self.port.close()
        self.port = None
        self.connected = False
        self.next_try = time.monotonic() + retry_in

    def try_connect(self):
        if time.monotonic() < max(self.next_try, self.released_until):
            return
        try:
            self.port = Port(self.args.port, self.args.baud, self.args.block)
        except OSError as e:
            self.port = None
            self.next_try = time.monotonic() + 5
            if self._last_err != str(e):
                log(f"cannot open {self.args.port}: {e}")
                self._last_err = str(e)
            return
        self._last_err = None
        try:
            st = self.port.status()
        except (ProtocolError, OSError) as e:
            self.drop_port(f"open, but no recorder reply ({e}); is the recorder firmware loaded? retry in 10 s", 10)
            return
        prev, self.last_status = self.last_status, st
        log(f"recorder found on {self.args.port}: " + " ".join(f"{k}={v}" for k, v in st.items()))
        try:
            if not self.ever_connected:
                kind = self.check_previous_boot()
                self.ever_connected = True
            else:
                kind = "reconnect"
                if prev and st.get("boots") != prev.get("boots"):
                    lost = int(st["head"], 16) < int(prev["head"], 16)
                    log(f"the FPGA restarted while we were away (boots {prev.get('boots')} -> {st.get('boots')}); "
                        + ("its ring was lost (power loss?)" if lost else "its ring was kept"))
                self.watch_incidents()
            run_op(self.port, "mark", f"{kind} {self.tel.ident()}")
            self.inc_seen = int(self.port.status()["inc"])
        except (ProtocolError, OSError) as e:
            self.drop_port(f"start-up exchange failed: {e}", 10)
            return
        self.connected = True
        self.fails = 0

    def check_previous_boot(self):
        """Save the ring tail if the previous boot ended badly. Returns the mark kind (boot / restart)."""
        t0 = time.monotonic()
        body, _ = self.port.tail(self.args.check_bytes)
        verdict, boot = check_previous(parse_entries(body))
        took = time.monotonic() - t0
        if boot == self.tel.boot_id:
            # The daemon restarted within this boot. A gap means it was gone or frozen for >= the gap threshold,
            # e.g. killed by the OOM killer in a swap storm: worth keeping. A quick restart is not.
            log(f"same boot as the last session in the ring (daemon restart); it ended {verdict}")
            if verdict == "incident":
                self.save_tail(f"restart-{boot}-incident", body)
            return "restart"
        log(f"previous boot {boot or '?'}: {verdict} (read {len(body)} bytes in {took:.1f} s, "
            f"{self.port.retries} resends)")
        if verdict in ("unclean", "incident"):
            self.save_tail(f"prev-{boot or 'unknown'}-{verdict}", body)
        return "boot"

    def save_tail(self, label, body):
        os.makedirs(self.args.dumps, exist_ok=True)
        path = os.path.join(self.args.dumps, datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{label}.log")
        with open(path, "wb") as f:
            f.write(b"# fpgarec ring tail saved %s by boot %s; status: %s\n" % (
                time.strftime("%Y-%m-%dT%H:%M:%S").encode(), self.tel.boot_id.encode(),
                " ".join(f"{k}={v}" for k, v in (self.last_status or {}).items()).encode()))
            f.write(body)
        log(f"saved {len(body)} bytes of the ring to {path}")
        try:
            run_op(self.port, "mark", f"saved {label}")     # so no later daemon saves the same incident again
        except ProtocolError as e:
            log(f"could not write the saved mark: {e}")

    def watch_incidents(self):
        """Poll the FPGA's status; if it counted a new incident (a gap: this boot froze or stalled, or records
        stopped getting through), save the ring tail around it."""
        st = self.port.status()
        prev, self.last_status = self.last_status, st
        if prev and prev.get("boots") != st.get("boots"):
            log(f"the FPGA restarted under us (boots {prev.get('boots')} -> {st.get('boots')}); "
                + ("its ring was lost" if int(st["head"], 16) < int(prev["head"], 16) else "its ring was kept"))
        if "warns" in st and st["warns"].isdigit():
            w = int(st["warns"])
            if self.warns_seen is not None and w > self.warns_seen:
                log(f"the FPGA's predictor warned of a stall {w - self.warns_seen} time(s) (nn={st.get('nn', '?')})")
            self.warns_seen = w
        inc = int(st["inc"])
        if self.inc_seen is None or inc < self.inc_seen:      # first poll, or the ring was cleared
            self.inc_seen = inc
            return
        if inc > self.inc_seen:
            log(f"the FPGA counted {inc - self.inc_seen} new incident(s) during this boot")
            body, _ = self.port.tail(self.args.incident_bytes, self.tick)
            self.save_tail(f"boot-{self.tel.boot_id}-incident{inc}", body)
            self.inc_seen = inc

    def serve_client(self, conn):
        conn.settimeout(2)
        try:
            data = b""
            while b"\n" not in data and len(data) < 512:
                chunk = conn.recv(512)
                if not chunk:
                    break
                data += chunk
            line, _, extra = data.partition(b"\n")
            op, _, arg = line.decode(errors="replace").strip().partition(" ")
            need = blk_write_size(arg) if op == "blk" else None     # 'blk w' data follows its line
            body = b""
            if need is not None:
                body = extra[:need]
                conn.settimeout(10)
                while len(body) < need:
                    chunk = conn.recv(min(65536, need - len(body)))
                    if not chunk:
                        break
                    body += chunk
            left = self.released_until - time.monotonic()
            if op in ("release", "resume"):
                payload = (self.release(arg) if op == "release" else self.resume()).encode()
                reply = b"OK %d\n" % len(payload) + payload
            elif left > 0:
                reply = b"ERR port released for another %d s ('fpgarec.py resume' takes it back)\n" % left
            elif not self.connected:
                reply = b"ERR recorder not connected (see the daemon's log)\n"
            else:
                try:
                    payload = run_op(self.port, op, arg, self.tick, body)
                    reply = b"OK %d\n" % len(payload) + payload
                except ProtocolError as e:
                    reply = b"ERR %s\n" % str(e).encode()
                except OSError as e:
                    self.drop_port(e)
                    reply = b"ERR port lost\n"
            # A big reply (a 10 MB dump) goes out in pieces with a tick between them, so a slow reader can't hold
            # up the heartbeat: on 2026-12-24 an older client's quadratic read loop blocked sendall for ~0.6 s at
            # the end of a 9.7 MB dump, one record came 1.57 s late, and the predictor learned a stall from it.
            self.tick()
            conn.settimeout(900)
            view = memoryview(reply)
            for i in range(0, len(view), SEND_PIECE):
                conn.sendall(view[i:i + SEND_PIECE])
                self.tick()
        except OSError:
            pass
        finally:
            conn.close()

    def release(self, arg):
        """Let go of the port for a while (someone else wants the UART): stop mark first, so the FPGA's gap
        detector is disarmed and the pause is not counted as an incident."""
        try:
            secs = min(max(int(arg or 600), 1), RELEASE_MAX)
        except ValueError:
            return f"not a number of seconds: {arg!r}"
        note = ""
        if self.connected:
            note = self.nn_save()
            try:
                run_op(self.port, "mark", f"stop release {secs}s {self.tel.ident()}")
            except (ProtocolError, OSError) as e:
                note = f" (the stop mark failed: {e}; the FPGA may log a gap)"
        self.drop_port(f"released for {secs} s on request", 0)
        self.released_until = time.monotonic() + secs
        try:
            path = release_file(self.args.port)
            with open(path + ".new", "w") as f:
                f.write(f"{self.tel.boot_id} {boottime() + secs:.1f}\n")
            os.replace(path + ".new", path)
        except OSError as e:
            note += f" (could not record it for a restarted daemon: {e})"
        self.last_ok = None
        log(f"port released for {secs} s{note}")
        return f"port released for {secs} s{note}; 'fpgarec.py resume' takes it back sooner"

    def nn_save(self):
        """Ask the FPGA to write its predictor's learned state to the card before something may reset it (a
        release for a board test, or our shutdown, which on an Alta power-off also cuts the FPGA's power). Older
        firmware ("ERR unknown command") and no card ("ERR card") are fine. Returns a note for the reply."""
        try:
            reply = self.port.request(b"!nn save", b"OK", tries=2, budget=0)
        except (ProtocolError, OSError) as e:
            return f" (predictor not saved: {e})"
        if reply == b"OK":
            log("predictor state saved to the card")
            return ""
        return "" if b"unknown" in reply else f" (predictor not saved: {reply.decode(errors='replace')})"

    def resume(self):
        was = self.released_until > time.monotonic()
        self.released_until = 0.0
        self.next_try = 0.0
        try:
            os.unlink(release_file(self.args.port))
        except OSError:
            pass
        if was:
            log("resume requested; reopening the port")
        return "reopening the port" if was else "the port was not released"

    def tick(self):
        """Send the next R record if it is due (from the main loop, and between the lines of long operations)."""
        now = time.monotonic()
        if now < self.next_rec:
            return
        rec = self.tel.record()          # keeps the cpu/irq rates current even while disconnected
        if self.connected:
            try:
                reply = self.port.request(b"R " + clean(rec), b"OK", tries=3, budget=0)
                if reply != b"OK":
                    raise ProtocolError(reply.decode(errors="replace"))
                self.fails = 0
                t = time.monotonic()
                if self.last_ok is not None and t - self.last_ok > 5:
                    log(f"{t - self.last_ok:.0f} s since the last stored record (this process was "
                        f"frozen or the link stalled); checking the FPGA for an incident")
                    self.next_poll = 0.0
                self.last_ok = t
                if t >= self.next_poll and not self.in_tick:
                    self.next_poll = t + self.args.poll
                    self.in_tick = True
                    try:
                        self.watch_incidents()
                    finally:
                        self.in_tick = False
            except ProtocolError as e:
                self.fails += 1
                self.next_poll = 0.0             # check status (restart? incident?) once records flow again
                log(f"record {self.tel.seq} not stored: {e}")
                if self.fails >= 5:
                    self.drop_port("5 records in a row failed")
            except OSError as e:
                self.drop_port(e)
        self.next_rec += self.args.period
        if self.next_rec < now:
            self.next_rec = now + self.args.period

    def stop(self, *_):
        self.running = False

    def run(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.next_rec = time.monotonic()
        while self.running:
            if not self.port:
                self.try_connect()
            fds = [self.lsock] + ([self.port.fd] if self.port else [])
            try:
                r, _, _ = select.select(fds, [], [], max(0.0, min(self.next_rec - time.monotonic(), 1.0)))
            except InterruptedError:
                continue
            if self.lsock in r:
                try:
                    conn, _ = self.lsock.accept()
                    self.serve_client(conn)
                except BlockingIOError:
                    pass
            if self.port and self.port.fd in r:
                try:
                    n = self.port.drain()
                    if n:
                        log(f"discarded {n} unasked bytes from the FPGA")
                except OSError as e:
                    self.drop_port(e)
            self.tick()
        if self.connected:
            self.nn_save()
            try:
                run_op(self.port, "mark", f"stop {self.tel.ident()}")
                log(f"stop mark written ({self.port.retries} resends this run)")
            except (OSError, ProtocolError) as e:
                log(f"could not write the stop mark: {e}")
        if self.port:
            self.port.close()
        try:
            os.unlink(self.args.sock)
        except OSError:
            pass


# ---------------------------------------------------------------- client

def ask(args, op, arg="", data=b""):
    if args.direct:
        port = Port(args.port, args.baud, args.block)
        try:
            return run_op(port, op, arg, data=data)
        except ProtocolError as e:
            sys.exit(f"fpgarec: {e}")
        finally:
            port.close()
    socks = [args.sock] if args.sock else [DEFAULT_SOCK, SYSTEM_SOCK]
    s = None
    for path in socks:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
            break
        except OSError:
            s.close()
            s = None
    if s is None:
        sys.exit(f"fpgarec: no daemon at {' or '.join(socks)} (start 'fpgarec.py daemon', or use --direct)")
    s.sendall(f"{op} {arg}".strip().encode() + b"\n" + data)
    s.settimeout(900)
    parts = []                           # joined once: 'out += chunk' was quadratic (~1 s for 10 MB here)
    while True:
        chunk = s.recv(1 << 20)
        if not chunk:
            break
        parts.append(chunk)
    out = b"".join(parts)
    head, _, payload = out.partition(b"\n")
    if not head.startswith(b"OK "):
        sys.exit(f"fpgarec: {head.decode(errors='replace') or 'empty reply from the daemon'}")
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--block", type=int, default=4096, help="largest ring read request (default 4096, the firmware's cap)")
    ap.add_argument("--sock", help=f"daemon socket (default {DEFAULT_SOCK}; clients also try {SYSTEM_SOCK})")
    ap.add_argument("--direct", action="store_true", help="open the port instead of asking the daemon")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("daemon")
    d.add_argument("--period", type=float, default=1.0, help="seconds between records (default 1)")
    d.add_argument("--dumps", default=DEFAULT_DUMPS, help=f"where ring tails are saved (default {DEFAULT_DUMPS})")
    d.add_argument("--check-bytes", type=int, default=256 * 1024,
                   help="ring tail read at start to check the previous boot (default 256 KiB, ~3 s at 1 Mbaud)")
    d.add_argument("--incident-bytes", type=int, default=128 * 1024,
                   help="ring tail saved when an incident happens during this boot (default 128 KiB)")
    d.add_argument("--poll", type=float, default=30.0, help="seconds between incident checks (default 30)")
    d.add_argument("--boot-id", help=argparse.SUPPRESS)          # tests: pretend to be another boot
    sub.add_parser("status")
    sub.add_parser("time")
    g = sub.add_parser("gap")
    g.add_argument("seconds", type=int)
    m = sub.add_parser("mark")
    m.add_argument("text", nargs="+")
    c = sub.add_parser("clear")
    c.add_argument("--yes", action="store_true", help="really empty the ring")
    du = sub.add_parser("dump")
    du.add_argument("--bytes", type=int, default=1024 * 1024, help="the newest N bytes (default 1 MiB)")
    du.add_argument("--all", action="store_true", help="everything the ring holds (slow on a large ring)")
    du.add_argument("--pretty", action="store_true", help="FPGA counter as seconds since its power-up")
    du.add_argument("-o", "--out", help="write here instead of stdout")
    rl = sub.add_parser("release", help="the daemon closes the port for S seconds (default 600, max 86400)")
    rl.add_argument("seconds", nargs="?", type=int, default=600)
    sub.add_parser("resume", help="the daemon reopens the port now")
    led = sub.add_parser("led", help="the FPGA's RGB status LED (firmware v7+): show a colour for a while, or "
                         "go back to the automatic status colours; with no colour, print what it shows now")
    led.add_argument("color", nargs="?", help="auto, rrggbb hex or one of: " + ", ".join(LED_NAMES))
    led.add_argument("seconds", nargs="?", type=int, default=60, help="1-3600 (default 60); then back to auto")
    nn = sub.add_parser("nn", help="the FPGA's stage-1 predictor (nn/SPEC.md)")
    nn.add_argument("action", choices=["info", "on", "off", "save", "abort", "load", "get", "check"])
    nn.add_argument("file", nargs="?", help="image (load/get) or test vectors (check)")
    bk = sub.add_parser("blk", help="the TF card's file store (firmware v9): raw blocks of its partition, LBAs "
                        "relative to it; 'info' shows where it is")
    bk.add_argument("action", choices=["info", "read", "write", "zero"])
    bk.add_argument("lba", nargs="?", type=lambda v: int(v, 16), help="first block (hex)")
    bk.add_argument("--force", action="store_true", help="write/zero even when the store holds a filesystem")
    bk.add_argument("rest", nargs="*", help="read: COUNT [FILE] (default stdout); zero: COUNT; write: FILE "
                    "(whole blocks; default stdin)")
    args = ap.parse_args()

    if args.cmd == "blk":
        if args.action == "info":
            print(ask(args, "blk", "info").decode(errors="replace"))
            return
        if args.lba is None:
            sys.exit(f"fpgarec: blk {args.action} needs an LBA (hex)")
        args.file = args.rest[-1] if args.rest and (args.action == "write" or len(args.rest) > 1) else None
        args.count = int(args.rest[0]) if args.rest and args.action != "write" and args.rest[0].isdigit() else None
        if args.action in ("write", "zero") and not args.force and ask(args, "blk", "r 0 1")[510:512] == b"\x55\xaa":
            sys.exit("fpgarec: the store holds a filesystem: raw writes would corrupt it and go around ~/FPGA's "
                     "local copy of it. Use the mounted store (or ~/FPGA/storage.img); --force if you really mean it")
        if args.action == "write":
            data = open(args.file or "/dev/stdin", "rb").read()
            if not data or len(data) % 512:
                sys.exit("fpgarec: blk write needs whole 512-byte blocks")
            for i in range(0, len(data), BLK_REQ_MAX * 512):
                piece = data[i:i + BLK_REQ_MAX * 512]
                ask(args, "blk", f"w {args.lba + i // 512:x} {len(piece) // 512}", piece)
            print(f"wrote {len(data) // 512} blocks at {args.lba:x}, crc32 {zlib.crc32(data):08x}")
            return
        if not args.count:
            sys.exit(f"fpgarec: blk {args.action} needs a block count")
        if args.action == "zero":
            for i in range(0, args.count, BLK_Z_REQ_MAX):
                ask(args, "blk", f"z {args.lba + i:x} {min(BLK_Z_REQ_MAX, args.count - i)}")
            print(f"zeroed {args.count} blocks at {args.lba:x}")
            return
        out = open(args.file, "wb") if args.file else sys.stdout.buffer
        for i in range(0, args.count, BLK_REQ_MAX):
            out.write(ask(args, "blk", f"r {args.lba + i:x} {min(BLK_REQ_MAX, args.count - i)}"))
        out.flush()
        return

    if args.cmd == "nn":
        if args.action in ("load", "get", "check") and not args.file:
            sys.exit(f"fpgarec: nn {args.action} needs a file")
        if args.action in ("load", "check"):
            arg = f"{args.action} {os.path.abspath(args.file)}"
        else:
            arg = args.action
        out = ask(args, "nn", arg)
        if args.action == "get":
            with open(args.file, "wb") as f:
                f.write(out)
            print(f"wrote {len(out)} bytes to {args.file}, crc32 {zlib.crc32(out):08x}")
        else:
            print(out.decode(errors="replace"))
        return

    if args.cmd == "led":
        if not args.color:
            print(ask(args, "led", "").decode(errors="replace"))
            return
        c = args.color.lower().lstrip("#")
        c = LED_NAMES.get(c, c)
        arg = "auto" if c == "auto" else f"{c} {args.seconds}"
        if not LED_ARG.fullmatch(arg):
            sys.exit("fpgarec: led needs auto, a colour name or rrggbb, and 1-3600 seconds")
        print(ask(args, "led", arg).decode())
        return

    if args.cmd in ("release", "resume"):
        if args.direct:
            sys.exit("fpgarec: release/resume are daemon commands")
        print(ask(args, args.cmd, str(args.seconds) if args.cmd == "release" else "").decode())
        return
    if args.cmd == "daemon":
        args.sock = args.sock or DEFAULT_SOCK
        Daemon(args).run()
        return
    if args.cmd == "clear" and not args.yes:
        sys.exit("fpgarec: clear empties the whole ring; add --yes")
    if args.cmd in ("status", "time", "clear"):
        print(ask(args, args.cmd).decode(errors="replace"))
        return
    if args.cmd == "gap":
        print(ask(args, "gap", str(args.seconds)).decode())
        return
    if args.cmd == "mark":
        print(ask(args, "mark", " ".join(args.text)).decode())
        return
    body = ask(args, "tail", "0" if args.all else str(args.bytes))
    if args.pretty:
        hz = 100_000_000
        mh = re.search(rb"\bhz=(\d+)", ask(args, "status"))
        if mh:
            hz = int(mh.group(1))
        body = "".join(f"{c / hz:14.3f} {k} {t}\n" for c, k, t in parse_entries(body)).encode()
    if args.out:
        with open(args.out, "wb") as f:
            f.write(body)
    else:
        sys.stdout.buffer.write(body)


if __name__ == "__main__":
    main()
