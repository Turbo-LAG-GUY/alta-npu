#!/usr/bin/env python3
"""Make rvtrace FEED files (lines '<delta_ms> <sealed line>') from a ring dump and the tpred test vectors.

  mkfeeds.py records RING N OUT [--status-every K]   the newest firmware session's R records as the daemon sends
                                                      them (nn= stripped, real spacing), a !status every K
  mkfeeds.py eval VEC OUT                             '!nn eval ...' lines exactly as 'fpgarec.py nn check' sends
  mkfeeds.py read RING N HEAD OUT                     N records to fill the ring, then '!read' 4096-byte chunks
                                                      from 0 to HEAD (a cold ring starts at 0)
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from fpgarec import seal          # noqa: E402  (same CRC-16 sealing as the daemon)

ENTRY = re.compile(rb"^([0-9a-fA-F]+) ([RMIXW]) ?(.*)$")
HZ = 60_000_000


def sealed(body):
    return seal(body).rstrip(b"\n")


def session_records(ring):
    lines = open(ring, "rb").read().split(b"\n")
    start = max(i for i, l in enumerate(lines) if b" M fpga firmware start" in l)
    prev = None
    for l in lines[start:]:
        m = ENTRY.match(l)
        if not m or m.group(2) != b"R":
            continue
        c = int(m.group(1), 16)
        dms = 0 if prev is None else (c - prev) * 1000 / HZ
        prev = c
        yield dms, re.sub(rb" nn=[-0-9,]+$", b"", m.group(3))


def records(ring, n, status_every, out):
    k = 0
    for dms, text in session_records(ring):
        out.write(b"%.3f %s\n" % (dms, sealed(b"R " + text)))
        k += 1
        if status_every and k % status_every == 0:
            out.write(b"5 %s\n" % sealed(b"!status"))
        if k >= n:
            break


def evalfeed(vec, out):
    out.write(b"0 %s\n" % sealed(b"!nn eval reset"))
    step = 0
    for line in open(vec, "rb"):
        line = line.rstrip(b"\n")
        if not line or line.startswith(b"#"):
            continue
        if line == b"B":
            body = b"!nn eval stop"
        else:
            cmd = line.partition(b" => ")[0]
            if cmd == b"Z":
                body = b"!nn eval crc"
            else:
                step += 1
                body = b"!nn eval #%d %s" % (step, cmd[2:])
        out.write(b"6 %s\n" % sealed(body))


def readfeed(ring, n, head, out):
    records(ring, n, 0, out)
    for start in range(0, head, 4096):
        out.write(b"6 %s\n" % sealed(b"!read %x %d" % (start, 4096)))


def main():
    a = sys.argv[1:]
    if a and a[0] == "records":
        se = int(a[a.index("--status-every") + 1]) if "--status-every" in a else 10
        with open(a[3], "wb") as out:
            records(a[1], int(a[2]), se, out)
    elif a and a[0] == "eval":
        with open(a[2], "wb") as out:
            evalfeed(a[1], out)
    elif a and a[0] == "read":
        with open(a[4], "wb") as out:
            readfeed(a[1], int(a[2]), int(a[3], 0), out)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
