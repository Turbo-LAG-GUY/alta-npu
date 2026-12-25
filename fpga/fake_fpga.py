#!/usr/bin/env python3
"""fake_fpga.py - a software stand-in for the Tang Nano 20K hang recorder (protocol v2), on a pseudo-terminal.

The reference for the firmware, and the way to test the Alta side (fpgarec.py) without the real board.

    python3 fake_fpga.py [--link PATH] [--size BYTES] [--gap S] [--baud N] [--loss P] [--block N]

  --link PATH  make PATH a symlink to the current pty (it moves to a fresh pty after each client leaves)
  --baud N     act like the BL616 at N baud: a 64-byte input buffer drained at N/10 bytes/s (bytes beyond it are
               dropped, like the real bridge), and replies paced at N/10 bytes/s
  --loss P     drop each byte the FPGA sends with probability P (tests the Alta side's retries)
  --block N    largest !read block the firmware returns (default 4096)
  SIGUSR1      simulate an FPGA power loss with an SDRAM-only ring: counter, ring and counts reset, boots += 1
  SIGUSR2      simulate a power-up with the ring kept (flash boot + TF card): ~3 s of LiteX BIOS text on the
               UART, input ignored, then "M fpga firmware start boots=<n> tf=ok"; the counter carries on

Protocol v2 (agreed with the FPGA session 2026-12-23; README.md has the table):
  every line, both ways, ends in " *XXXX" = CRC-16/CCITT-FALSE of the bytes before " *" (uppercase hex)
  the FPGA answers every line, never sends unasked:
    R <payload>          -> OK          (bad/missing CRC -> ERR crc; an R line is then stored as X <raw>)
    !status              -> S t=<hex> hz=<dec> recs=<n> head=<hex> tail=<hex> size=<dec> inc=<n> last_inc=<hex>
                              boots=<n> bad=<n>
    !time                -> T <hex>
    !mark <text>         -> OK          (stores "<counter> M <text>")
    !clear               -> OK          (tail = head; offsets are never reused)
    !gap <s>             -> OK
    !read <start> <len>  -> "B <start hex> <n> *XXXX\\n" + n raw ring bytes + "C <crc32 hex> *XXXX\\n"   (n <= len)
                            start < tail or start > head -> ERR range
  ring entries: "<counter hex> <R|M|I|X> <text>\\n"; I = "gap <s>" / "resume <s>"
  gap detector (firmware rule since 2026-12-23): every received line, good CRC or bad, refreshes the timer, and
  first stores "I resume <s>" if a gap is open; only a line starting with 'R' arms the detector (disarmed after a
  start until the first R line); "!mark stop" / "!mark stop <text>" disarms it after storing its M entry
  ("!mark stopper" does not); no gap is counted while a reply is being sent
  stage-1 predictor (nn/SPEC.md, reference nn/tpred.py): R entries get " nn=y0,y1,y2,y3", W entries on stall
  warnings, !status ends in "nn=... warns=n", !nn info|on|off|save|begin|put|commit|abort|get|eval as in the spec (abort: v6);
  the live image survives SIGUSR2 (it's on the card) and is lost on SIGUSR1 (no card)
  RGB status LED (firmware v7, README.md "RGB status LED"): !led auto | !led <rrggbb> <seconds 1-3600> -> OK,
  else "ERR led: auto|<rrggbb> <s>"; bare !led -> "I led=<state> rgb=<shown, >>4> load=<%> host=<s left> hw=none";
  led_state() is the reference for the firmware's colour choice (rainbow when
  idle, steady yellow -> red with load, green for NPU work, blinking warnings); !info -> "I recorder fake v7 tf=none led=<state>"
  file store (firmware v9, protocol from the FPGA session 2026-12-25; --files N gives the fake a split card whose p2
  holds N blocks, kept in memory, sparse): LBAs relative to p2, in hex; counts decimal. Out of p2 -> ERR range,
  no p2 -> ERR off.
    !cardinfo                  -> "I tf=ok ... files=<p2 start lba>+<count>" or "... files=none"
    !blk r <lba> <n>  (n<=8)   -> "B <lba hex> <n*512>" + raw bytes + "C <crc32 hex>"
    !blk w <lba> <n> <crc32>   -> "GO"; then exactly n*512 raw bytes -> OK | ERR crc | ERR timeout (1 s with no
                                  byte); back to line mode either way
    !blk z <lba> <n>  (n<=2048)-> OK, or "OK <done>" when it stopped early (the firmware stops after ~150 ms;
                                  the fake after --z-step blocks) and the rest needs another !blk z
    !cardsplit SPLIT-TF-CARD <blocks> -> OK (the fake only gains a p2 if it had none)
"""
import argparse
import os
import random
import re
import select
import signal
import sys
import time
import tty
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nn"))
import tpred  # noqa: E402

MAX_PAYLOAD = 200
BL616_BUFFER = 64
CARD_BLOCKS = 245_452_800        # the real card (125.7 GB)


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
    """Line without \\n -> body, or None if the CRC is missing or wrong."""
    body, sep, tail = line.rpartition(b" *")
    if not sep or len(tail) != 4:
        return None
    try:
        return body if int(tail, 16) == crc16(body) else None
    except ValueError:
        return None


def printable(data):
    return bytes(c if 0x20 <= c <= 0x7E else 0x3F for c in data[:MAX_PAYLOAD])


class Recorder:
    def __init__(self, size, gap_s, block, head_start=0, hz=100_000_000):
        self.size = size
        self.head_start = head_start
        self.hz = hz
        self.gap_s = gap_s
        self.block = block
        self.boots = 0
        self.tp = tpred.Predictor()      # the live predictor (its image is "on the card")
        self.snap = None                 # firmware v5: no '!nn get' snapshot yet
        self.tp_scratch = tpred.Predictor()
        self.tp_on = True
        self.tp_prev_c = None            # counter at the previous processed R line
        self.upload = None
        self.card_failed = False         # the fake has no card; kept so led_state() lists every case
        self.files = None                # v9 file store: (p2 start lba, block count), or None (no split)
        self.card = {}                   # p2 blocks written with something other than zeros: lba -> 512 bytes
        self.raw = None                  # an open '!blk w' (two-phase): what it waits for
        self.z_step = 2048
        self.blk_stats = {"r": 0, "w": 0, "z": 0, "crc": 0, "timeout": 0}
        self.power_up()

    def tp_break(self):
        self.tp.session_break()
        self.tp_prev_c = None
        self.last_r = None

    def power_up(self, card=False):
        if not card:                     # no TF card: the image lived in RAM only
            self.tp = tpred.Predictor()
            self.snap = None                 # firmware v5: no '!nn get' snapshot yet
        self.tp_break()
        self.t0 = time.monotonic_ns()
        self.ring = bytearray(self.size)
        self.head = self.head_start      # total bytes ever written (64-bit in the firmware)
        self.floor = self.head_start     # moved up by !clear
        self.recs = self.inc = self.last_inc = self.bad = 0
        self.last_rx = None              # monotonic time of the last received line
        self.armed = False               # set by R lines, cleared by "!mark stop"
        self.in_gap = False
        self.led_host = None             # (rrggbb bytes, monotonic expiry) from '!led <rrggbb> <s>'
        self.load_s, self.busy = 0.0, False  # smoothed load (%) and the busy flag, for the LED
        self.npu_hold = 0                # records left showing NPU activity (green)
        self.late = False                # armed and this R line came >= tpred.LATE_MS after the previous R line
        self.last_r = None               # monotonic time of the last R line (caution's silence counts R lines only)
        self.boot_ns = time.monotonic_ns()
        self.boots += 1

    def counter(self):
        return (time.monotonic_ns() - self.t0) * self.hz // 1_000_000_000

    def tail(self):
        return max(self.floor, self.head - self.size)

    def store(self, kind, text):
        data = b"%x %s %s\n" % (self.counter(), kind, text)
        for b in data:
            self.ring[self.head % self.size] = b
            self.head += 1
        if kind in (b"R", b"W"):
            self.recs += kind == b"R"
        elif kind == b"X":
            self.bad += 1
        elif kind == b"I" and text.startswith(b"gap"):
            self.inc += 1
            self.last_inc = self.counter()

    def heartbeat(self, now, line):
        if self.in_gap:
            self.store(b"I", b"resume %d" % round(now - self.last_rx))
            self.in_gap = False
        self.last_rx = now
        if line[:1] == b"R":             # a garbled R line still shows that records are flowing
            # v7: late = armed and >= 1150 ms since the previous R line, whether nn is on or off; the first R line
            # after a stop or a session break is never late
            self.late = self.armed and self.last_r is not None and (now - self.last_r) * 1000 >= tpred.LATE_MS
            self.last_r = now
            self.armed = True

    def check_gap(self, now):
        if self.armed and not self.in_gap and self.last_rx is not None and now - self.last_rx > self.gap_s:
            self.store(b"I", b"gap %d" % round(now - self.last_rx))
            self.in_gap = True

    def handle(self, line):
        """One received line (no \\n) -> reply bytes."""
        body = unseal(line)
        if body is None:
            if line.startswith(b"R"):
                self.store(b"X", printable(line))
            return seal(b"ERR crc")
        if body.startswith(b"R"):
            payload = printable(body[2:] if body.startswith(b"R ") else body[1:])
            warned, extra = False, b""
            if self.tp_on and tpred.parse_record(payload)[b"mem"] is not None:
                c = self.counter()
                d = 0 if self.tp_prev_c is None else c - self.tp_prev_c
                d32 = tpred.INT32_MAX if d > tpred.INT32_MAX else d
                self.tp_prev_c = c
                y, _, _, _, warned = self.tp.step(d32 // (self.hz // 1000), tpred.parse_record(payload))
                extra = b" " + tpred.nn_field(y)
            self.load_update(payload)
            self.store(b"R", payload + extra)
            if warned:
                self.store(b"W", b"stall y=%d %s" % (self.tp_last()[0], tpred.nn_field(self.tp_last())))
            return seal(b"OK")
        if not body.startswith(b"!"):
            return seal(b"ERR expected R or !command")
        cmd, _, arg = body[1:].partition(b" ")
        if cmd == b"status":
            nn = tpred.nn_field(self.tp_last()) if self.tp_on else b"nn=off"
            return seal(b"S t=%x hz=%d recs=%d head=%x tail=%x size=%d inc=%d last_inc=%x boots=%d bad=%d %s warns=%d" % (
                self.counter(), self.hz, self.recs, self.head, self.tail(), self.size, self.inc, self.last_inc,
                self.boots, self.bad, nn, self.tp.warns))
        if cmd == b"nn":
            return seal(self.nn_command(arg))
        if cmd == b"led":
            return seal(self.led_command(arg))
        if cmd == b"info":
            return seal(b"I recorder fake v7 tf=none led=" + self.led_state()[0].encode())
        if cmd == b"time":
            return seal(b"T %x" % self.counter())
        if cmd == b"mark":
            self.store(b"M", printable(arg))
            if arg == b"stop" or arg.startswith(b"stop "):
                self.armed = False
                self.tp_break()
            return seal(b"OK")
        if cmd == b"clear":
            self.floor = self.head
            self.recs = self.inc = self.last_inc = self.bad = 0
            return seal(b"OK")
        if cmd == b"gap":
            try:
                self.gap_s = max(1, int(arg))
            except ValueError:
                return seal(b"ERR gap needs whole seconds")
            return seal(b"OK")
        if cmd == b"cardinfo":
            files = b"files=%d+%d" % self.files if self.files else b"files=none"
            return seal(b"I tf=ok init=done blocks=%d data=2064 next=%d " % (CARD_BLOCKS - 2064 - (self.files[1] if
                        self.files else 0), self.recs) + files)
        if cmd == b"cardsplit":
            parts = arg.split()
            if len(parts) != 2 or parts[0] != b"SPLIT-TF-CARD" or not parts[1].isdigit():
                return seal(b"ERR cardsplit needs SPLIT-TF-CARD <blocks>")
            if not self.files:
                n = int(parts[1])
                start = (CARD_BLOCKS - n) // 2048 * 2048
                self.files = (start, CARD_BLOCKS - start)
            return seal(b"OK")
        if cmd == b"blk":
            return self.blk_command(arg)
        if cmd == b"read":
            try:
                s, n = arg.split()
                start, want = int(s, 16), int(n)
            except ValueError:
                return seal(b"ERR read needs <start hex> <len dec>")
            if start < self.tail() or start > self.head or want < 0:
                return seal(b"ERR range")
            n = min(want, self.block, self.head - start)
            data = bytes(self.ring[(start + i) % self.size] for i in range(n))
            return seal(b"B %x %d" % (start, n)) + data + seal(b"C %08x" % zlib.crc32(data))
        return seal(b"ERR unknown command")

    def blk_command(self, arg):
        """!blk r|w|z (firmware v9 file store). Returns the reply; '!blk w' opens raw mode (self.raw) after GO."""
        parts = arg.split()
        try:
            sub = parts[0]
            lba, n = int(parts[1], 16), int(parts[2])
            crc = int(parts[3], 16) if sub == b"w" else None
            if len(parts) != (4 if sub == b"w" else 3) or sub not in (b"r", b"w", b"z"):
                raise ValueError
        except (IndexError, ValueError):
            return seal(b"ERR blk needs r|z <lba hex> <n> or w <lba hex> <n> <crc32 hex>")
        if not self.files:
            return seal(b"ERR off")
        if n < 1 or n > (2048 if sub == b"z" else 8) or lba < 0 or lba + n > self.files[1]:
            return seal(b"ERR range")
        if sub == b"r":
            self.blk_stats["r"] += n
            data = b"".join(self.card.get(lba + i, bytes(512)) for i in range(n))
            return seal(b"B %x %d" % (lba, len(data))) + data + seal(b"C %08x" % zlib.crc32(data))
        if sub == b"z":
            done = min(n, self.z_step)
            for i in range(done):
                self.card.pop(lba + i, None)
            self.blk_stats["z"] += done
            return seal(b"OK" if done == n else b"OK %d" % done)
        self.raw = {"lba": lba, "n": n, "crc": crc, "data": b"", "t": time.monotonic()}
        return seal(b"GO")

    def raw_bytes(self, buf, now):
        """Feed received bytes to an open '!blk w'. -> (rest of buf, reply or None)."""
        need = self.raw["n"] * 512 - len(self.raw["data"])
        if buf:
            self.raw["data"] += buf[:need]
            self.raw["t"] = now
            buf = buf[need:]
        if len(self.raw["data"]) < self.raw["n"] * 512:
            return buf, None
        w, self.raw = self.raw, None
        if zlib.crc32(w["data"]) != w["crc"]:
            self.blk_stats["crc"] += 1
            return buf, seal(b"ERR crc")
        for i in range(w["n"]):
            block = w["data"][i * 512:(i + 1) * 512]
            if block.count(0) == 512:
                self.card.pop(w["lba"] + i, None)
            else:
                self.card[w["lba"] + i] = block
        self.blk_stats["w"] += w["n"]
        return buf, seal(b"OK")

    def raw_timeout(self, now):
        if self.raw and now - self.raw["t"] > 1.0:
            self.raw = None
            self.blk_stats["timeout"] += 1
            return seal(b"ERR timeout")
        return None

    # RGB status LED (README.md, "RGB status LED"; Jordan 2026-12-25: "rainbow cycle on idle and change color from
    # yellow to red on load"). Colours are full-scale here; the firmware shows every colour at ~1/16 brightness.
    LOAD_ON, LOAD_OFF = 20, 15                   # % : busy from >= 20 (one core of six is ~17 %), idle again below 15
    CYCLE_S = 6.0                                # one turn of the rainbow
    NPU_HOLD = 3                                 # green stays 3 records (~3 s) after the last NPU interrupt

    def load_update(self, payload):
        """Per processed R record: load = cpu= (busy % of all six cores), smoothed 1/4 per record, with
        hysteresis. npu= is an interrupt rate, not a %, so it isn't part of it."""
        n = re.search(rb"\bnpu=(\d+)", payload)        # NPU interrupts/s: any at all = NPU work (idle is 0)
        if n:
            self.npu_hold = self.NPU_HOLD if int(n.group(1)) > 0 else max(self.npu_hold - 1, 0)
        m = re.search(rb"\bcpu=(\d+)", payload)
        if not m:
            return
        self.load_s += (min(int(m.group(1)), 100) - self.load_s) / 4
        self.busy = self.load_s >= (self.LOAD_OFF if self.busy else self.LOAD_ON)

    def load_rgb(self):
        """Yellow (ffc000) at LOAD_ON -> orange (ff6000) halfway -> red (ff0000) at 100 %."""
        f = min(max((self.load_s - self.LOAD_ON) / (100 - self.LOAD_ON), 0.0), 1.0)
        return b"ff%02x00" % round(0xc0 * (1 - f))

    def cycle_rgb(self, now):
        """Full-saturation hue wheel, red -> yellow -> green -> cyan -> blue -> magenta, one turn per CYCLE_S."""
        h = (now % self.CYCLE_S) / self.CYCLE_S * 6
        x = round(255 * (1 - abs(h % 2 - 1)))
        r, g, b = [(255, x, 0), (x, 255, 0), (0, 255, x), (0, x, 255), (x, 0, 255), (255, 0, x)][int(h) % 6]
        return b"%02x%02x%02x" % (r, g, b)

    def led_state(self, now=None):
        """-> (state, rrggbb) the LED shows now; the first matching rule wins. Blinking colours are the alarms, so
        they can't be mistaken for the steady load colours."""
        now = time.monotonic() if now is None else now
        blink = lambda hz, rgb: rgb if (now * hz * 2) % 2 < 1 else b"000000"
        if time.monotonic_ns() - self.boot_ns < 500_000_000:
            return "start", b"ffffff"
        if self.card_failed:
            return "card", b"ff00ff"
        quiet = now - self.last_rx if self.armed and self.last_rx is not None else 0.0      # any line
        quiet_r = now - self.last_r if self.armed and self.last_r is not None else 0.0      # R lines only
        if self.in_gap or quiet > self.gap_s:
            return "stall", blink(2, b"ff0000")          # no line for the gap time (10 s by default): red, 2 Hz
        if self.led_host and now < self.led_host[1]:
            return "host", self.led_host[0]
        if self.tp_on and not self.tp.armed:
            return "warned", blink(1, b"ff6000")         # the predictor warned; until 3 calm records re-arm it
        if (self.tp_on and self.tp.above >= 1) or self.late or quiet_r >= tpred.STALL_MS / 1000:
            return "caution", blink(0.5, b"ffc000")      # rising, a late record, or silent >= 1.5 s so far
        if not self.armed:
            return "waiting", b"0000ff"                  # before the first R line, or after a clean stop
        if self.npu_hold:
            return "npu", b"00ff00"                      # NPU work (Jordan: "use green for npu activity")
        if self.busy:
            return "load", self.load_rgb()
        return "idle", self.cycle_rgb(now)

    def led_command(self, arg):
        if arg == b"":                               # v7: "I led=<state> rgb=<shown> load=<%> host=<s left> hw=..."
            now = time.monotonic()
            state, rgb = self.led_state(now)
            shown = b"".join(b"%02x" % (int(rgb[i:i + 2], 16) >> 4) for i in (0, 2, 4))
            left = max(0, int(self.led_host[1] - now + 0.999)) if self.led_host and now < self.led_host[1] else 0
            return b"I led=%s rgb=%s load=%d host=%d hw=none" % (state.encode(), shown, round(self.load_s), left)
        if arg == b"auto":
            self.led_host = None
            return b"OK"
        parts = arg.split()
        if len(parts) == 2 and re.fullmatch(rb"[0-9a-fA-F]{6}", parts[0]) and parts[1].isdigit() and 1 <= int(parts[1]) <= 3600:
            self.led_host = (parts[0].lower(), time.monotonic() + int(parts[1]))
            return b"OK"
        return b"ERR led: auto|<rrggbb> <s>"

    def tp_last(self):
        return self.tp.pending[-1]["y"] if self.tp.pending else [0, 0, 0, 0]

    def nn_command(self, arg):
        sub, _, rest = arg.partition(b" ")
        p = self.tp
        if sub == b"info":
            st = b" ".join(b"s%d=%d/%d/%d/%d" % (k, *p.stats[k]) for k in range(tpred.NOUT))
            return b"I nn v%d on=%d trained=%d warns=%d bias=%s %s slot=A gen=1" % (
                tpred.VERSION, self.tp_on, p.trained, p.warns, b",".join(b"%d" % b for b in p.bias), st)
        if sub in (b"on", b"off"):
            if sub == b"on" and not self.tp_on:
                self.tp_break()          # nothing was watched while off
            self.tp_on = sub == b"on"
            return b"OK"
        if sub == b"save":
            return b"OK"
        if sub == b"begin":
            if rest.strip() != b"%d" % tpred.IMG_SIZE:
                return b"ERR size"
            self.upload = bytearray(tpred.IMG_SIZE)
            self.snap = None                          # v5: the snapshot shared the upload buffer
            return b"OK"
        if sub == b"abort":                           # firmware v6: closes an open upload; OK even with none
            self.upload = None
            self.snap = None
            return b"OK"
        if sub == b"put":
            try:
                off_s, hexdata = rest.split(b" ", 1)
                off, data = int(off_s, 16), bytes.fromhex(hexdata.decode())
            except ValueError:
                return b"ERR put needs <off hex> <hex>"
            if self.upload is None:
                return b"ERR no begin"
            if len(data) > 1024 or off + len(data) > len(self.upload):
                return b"ERR put needs <off hex> <hex>, at most 1024 bytes, inside the image"
            self.upload[off:off + len(data)] = data
            return b"OK"
        if sub == b"commit":
            if self.upload is None:
                return b"ERR commit needs a begin and <crc32 hex>"
            try:
                want = int(rest, 16)
            except ValueError:
                return b"ERR commit needs <crc32 hex>"
            if zlib.crc32(bytes(self.upload)) != want:
                return b"ERR crc"
            try:
                self.tp = tpred.Predictor.from_image(bytes(self.upload))
            except ValueError:
                return b"ERR image"
            self.upload = None
            self.snap = None
            self.tp_break()
            return b"OK"
        if sub == b"get":                             # firmware v5: served from a snapshot (see nn/SPEC.md)
            if self.upload is not None:
                return b"ERR busy"
            if rest.strip() == b"crc":
                if getattr(self, "snap", None) is None:
                    self.snap = p.image()
                return b"I crc=%08x trained=%d" % (zlib.crc32(self.snap), int.from_bytes(self.snap[12:16], "little"))
            try:
                off_s, n_s = rest.split()
                off, n = int(off_s, 16), int(n_s)
            except ValueError:
                return b"ERR get needs <off hex> <len>"
            if n > 1024 or off + n > tpred.IMG_SIZE:
                return b"ERR range"
            if off == 0 or getattr(self, "snap", None) is None:
                self.snap = p.image()
            return b"I " + self.snap[off:off + n].hex().encode()
        if sub == b"eval":
            q = self.tp_scratch
            if rest == b"reset":
                self.tp_scratch = tpred.Predictor()
                self.eval_last = (None, b"")
                return b"OK"
            if rest == b"stop":
                q.session_break()
                return b"OK"
            if rest == b"crc":
                return b"I crc=%08x trained=%d warns=%d" % (zlib.crc32(q.image()), q.trained, q.warns)
            step = None
            if rest.startswith(b"#"):                 # "#<n> ": a resend of step n gets the cached reply
                step_s, _, rest = rest[1:].partition(b" ")
                try:
                    step = int(step_s)
                except ValueError:
                    return b"ERR eval step"
                if step == getattr(self, "eval_last", (None, b""))[0]:
                    return self.eval_last[1]
            dt_s, _, payload = rest.partition(b" ")
            try:
                dt = int(dt_s)
            except ValueError:
                return b"ERR eval needs reset|stop|crc|[#<n>] <dt_ms> <payload>"
            r = q.step(dt, tpred.parse_record(payload))
            if r is None:
                reply = b"I skip"
            else:
                y, sym, idx, mask, warned = r
                reply = b"I %s sym=%02x idx=%s upd=%x w=%d" % (tpred.nn_field(y), sym, bytes(idx).hex().encode(), mask, warned)
            if step is not None:
                self.eval_last = (step, reply)
            return reply
        return b"ERR unknown nn command"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--link", help="make this path a symlink to the pty")
    ap.add_argument("--size", type=int, default=7 * 1024 * 1024, help="ring size in bytes (default 7 MiB)")
    ap.add_argument("--gap", type=int, default=10, help="gap threshold in seconds (default 10)")
    ap.add_argument("--baud", type=int, default=0, help="act like the BL616 at this baud (0 = ideal link)")
    ap.add_argument("--loss", type=float, default=0.0, help="drop each sent byte with this probability")
    ap.add_argument("--block", type=int, default=4096, help="largest !read block (default 4096, like the firmware)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--head-start", type=lambda v: int(v, 0), default=0,
                    help="first ring offset, e.g. 0xffffff00 to test 64-bit offsets across 2^32")
    ap.add_argument("--hz", type=int, default=100_000_000, help="counter rate (the board's recorder SoC: 60000000)")
    ap.add_argument("--drop-in", type=float, default=0.0, help="drop each received byte with this probability")
    ap.add_argument("--files", type=int, default=0, help="v9: a split card whose p2 holds this many blocks")
    ap.add_argument("--z-step", type=int, default=2048, help="v9: blocks one '!blk z' zeroes before 'OK <done>'")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    def new_pty():
        """A fresh pty pair. A real ttyUSB forgets its exclusive-open flag (TIOCEXCL) on the last close; a pty
        keeps it while the master is open, so after each client leaves we move to a new pty instead."""
        master, slave = os.openpty()
        tty.setraw(slave)                # no echo, no \\n -> \\r\\n, like a real UART
        path = os.ttyname(slave)
        os.close(slave)                  # like a real port: nobody holds it until the Alta side opens it
        if args.link:
            tmp = args.link + ".new"
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            os.symlink(path, tmp)
            os.replace(tmp, args.link)
        print(f"fake FPGA on {path}" + (f" (link {args.link})" if args.link else ""), flush=True)
        return master

    rec = Recorder(args.size, args.gap, args.block, args.head_start, args.hz)
    if args.files:
        start = (CARD_BLOCKS - args.files) // 2048 * 2048
        rec.files = (start, CARD_BLOCKS - start)
    rec.z_step = args.z_step
    signal.signal(signal.SIGHUP, lambda *_: print("blk stats", rec.blk_stats, "blocks held", len(rec.card), flush=True))
    signal.signal(signal.SIGUSR1, lambda *_: (rec.power_up(), print("power loss simulated", flush=True)))
    boot = {"until": 0.0, "next": 0.0, "n": 0}

    def start_boot(*_):
        boot.update(until=time.monotonic() + 3.0, next=0.0, n=0)
        print("power-up with BIOS banner simulated", flush=True)
    signal.signal(signal.SIGUSR2, start_boot)
    banner = [b"", b"        __   _ __      _  __", b"       / /  (_) /____ | |/_/", b"  BIOS built on Dec 23 2026",
              b"--=============== SoC ==================--", b"CPU:\t\tVexRiscv @ 60MHz", b"Memtest at 0x40000000 (2.0MiB)...",
              b"  Write: 0x40000000-0x40200000 2.0MiB", b"   Read: 0x40000000-0x40200000 2.0MiB", b"Memtest OK",
              b"--============== Boot ==================--", b"Booting from SPI Flash @ 0x00200000...", b"Executing booted program at 0x40000000"]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    master = new_pty()

    def send(reply):
        if args.loss:
            reply = bytes(b for b in reply if rng.random() >= args.loss)
        for i in range(0, len(reply), 256):
            os.write(master, reply[i:i + 256])
            if rate:
                time.sleep(len(reply[i:i + 256]) / rate)
        rec.last_rx = time.monotonic()   # no gap counted while replying
    had_client = False
    buf = b""
    level, level_t, dropped = 0.0, time.monotonic(), 0
    rate = args.baud / 10 if args.baud else 0
    try:
        while True:
            try:
                r, _, _ = select.select([master], [], [], 0.05)
            except InterruptedError:
                continue
            if boot["until"]:                # booting: the BIOS talks, nobody listens to the Alta
                now = time.monotonic()
                if now >= boot["next"] and boot["n"] < len(banner):
                    try:
                        os.write(master, banner[boot["n"]] + b"\r\n")
                    except OSError:
                        pass
                    boot["n"] += 1
                    boot["next"] = now + 3.0 / len(banner)
                if now >= boot["until"]:
                    boot["until"] = 0.0
                    rec.boots += 1
                    rec.armed, rec.in_gap = False, False
                    rec.tp_break()
                    rec.store(b"M", b"fpga firmware start boots=%d tf=ok" % rec.boots)
                if r:
                    try:
                        os.read(master, 4096)
                    except OSError:
                        pass
                    buf = b""
                continue
            if r:
                try:
                    data = os.read(master, 4096)
                    had_client = True
                except OSError:          # no one has the slave open
                    data = b""
                    if had_client:       # the client left: offer a fresh port (the recorder state is kept)
                        os.close(master)
                        master = new_pty()
                        had_client, buf = False, b""
                    time.sleep(0.1)
                if data and rate:        # the BL616's 64-byte buffer: what doesn't fit is lost
                    now = time.monotonic()
                    # This read may hold several paced writes if this loop woke late: count the new bytes as
                    # spread over up to the last 5 ms (a host burst bigger than the buffer still overflows).
                    spread = min(now - level_t, 0.005)
                    level = max(0.0, level - (now - level_t - spread) * rate)
                    level_t = now
                    room = max(int(BL616_BUFFER - level + spread * rate), 0)
                    if len(data) > room:
                        dropped += len(data) - room
                        print(f"BL616 overflow: dropped {len(data) - room} bytes ({dropped} total)", flush=True)
                        data = data[:room]
                    level = max(0.0, level + len(data) - spread * rate)
                if data and args.drop_in:
                    data = bytes(b for b in data if rng.random() >= args.drop_in)
                buf += data
                while True:
                    if rec.raw:              # an open '!blk w': raw bytes, not lines
                        rec.last_rx = time.monotonic()
                        buf, reply = rec.raw_bytes(buf, time.monotonic())
                        if reply is None:
                            break
                    elif b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.rstrip(b"\r")
                        if not line:
                            continue
                        rec.heartbeat(time.monotonic(), line)
                        reply = rec.handle(line)
                    else:
                        break
                    send(reply)
                if len(buf) > 4096 and not rec.raw:   # a line with no end: drop it, like a firmware line buffer
                    buf = b""
            reply = rec.raw_timeout(time.monotonic())
            if reply:
                buf = b""
                send(reply)
            rec.check_gap(time.monotonic())
    finally:
        if args.link and os.path.islink(args.link):
            os.unlink(args.link)


if __name__ == "__main__":
    main()
