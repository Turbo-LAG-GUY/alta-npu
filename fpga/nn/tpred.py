#!/usr/bin/env python3
"""tpred.py - bit-exact reference for the recorder's stage-1 predictor (spec: SPEC.md in this folder).

A hashed perceptron over geometric history lengths: the TAGE / perceptron idea from CPU branch prediction, applied
to the Alta's telemetry. Each R record becomes an 8-bit symbol; seven weight tables are indexed by hashes of the
last 0, 1, 2, 4, 8, 16 and 32 symbols; the sums predict four "branches" (stall, swap burst, memory dip, kernel
error) over the next 8 records, and the tables learn online when those outcomes are known. Integer only, no
multiplier besides the hash, no division: written to be ported line by line to C on the VexRiscv (RV32IM).

  python3 tpred.py replay RING.txt [--hz 60000000] [--image OUT.tp]   learn from a ring dump, print accuracy
  python3 tpred.py vectors RING.txt OUT.vec [--records N]               test vectors for the C port
  python3 tpred.py check OUT.vec                                        re-run vectors against this reference
"""
import argparse
import re
import struct
import sys
import zlib

VERSION = 1
L = (0, 1, 2, 4, 8, 16, 32)       # history length of each table (symbols before the current one)
NT = len(L)
ROWS = 256
NOUT = 4
OUT_NAMES = ("stall", "swap", "memdip", "error")
H = 8                             # outcome window: the next H processed records
THETA = 29                        # train when wrong or |y| <= THETA  (Jimenez: 1.93 * 8 weights + 14)
POS_STEP = 2                      # weight step when the outcome happened (it is rare); -1 when it didn't
WMAX = 127
HLEN = 1 + max(L)                 # current symbol + 32 before it
KEYS = (b"mem", b"swp", b"cpu", b"gpu", b"kerr", b"gerr")
INT32_MAX = 0x7FFFFFFF

# thresholds; parsed values are x100 (mem=1321 -> 132100)
MEM_B1, MEM_B2, MEM_B3 = 150000, 100000, 60000    # symbol bits 0-1: <1500 MiB -> 1, <1000 -> 2, <600 -> 3
SWAP_RISE = 100                                   # bit 2: swap used rose >= 1 MiB since the previous record
MEM_FALL = 5000                                   # bit 3: MemAvailable fell >= 50 MiB since the previous record
CPU_HI = 9000                                     # bit 4: cpu >= 90 %
GPU_HI = 30000                                    # bit 5: panfrost job irqs >= 300/s
LATE_MS = 1150                                    # bit 6: this record came >= 1150 ms after the previous one
                                                  # bit 7: kerr + gerr > 0
STALL_MS = 1500                                   # outcome 0: a record >= 1500 ms late in the window
SWAP_BURST = 800                                  # outcome 1: swap used rose >= 8 MiB in one record
MEM_DIP = 20000                                   # outcome 2: MemAvailable <= this record's - 200 MiB
                                                  # outcome 3: a record with kerr + gerr > 0
WARN_N = 3                                        # W after 3 records in a row with y_stall >= THETA

IMG_MAGIC = b"TP01"
IMG_HDR = 96
IMG_SIZE = IMG_HDR + NT * ROWS * NOUT             # 7264 bytes


def sat32(v):
    return INT32_MAX if v > INT32_MAX else -INT32_MAX if v < -INT32_MAX else v


def parse_value(s):
    """Decimal text -> value x 100, truncated toward zero, saturated to +-INT32_MAX; None if no digit."""
    i, n, neg, digits, v = 0, len(s), False, 0, 0
    if i < n and s[i] == 0x2D:                      # '-'
        neg, i = True, 1
    while i < n and 0x30 <= s[i] <= 0x39:
        if v < 100_000_000_000:                     # keep consuming digits, stop growing (no overflow in C)
            v = v * 10 + (s[i] - 0x30)
        digits += 1
        i += 1
    v *= 100
    if i < n and s[i] == 0x2E:                      # '.': at most two fraction digits, the rest ignored
        i += 1
        if i < n and 0x30 <= s[i] <= 0x39:
            v += (s[i] - 0x30) * 10
            digits += 1
            i += 1
            if i < n and 0x30 <= s[i] <= 0x39:
                v += s[i] - 0x30
                digits += 1
    if digits == 0:
        return None
    return sat32(-v if neg else v)


def parse_record(payload):
    """R payload (bytes after 'R ') -> {key: value or None}. Tokens are split on single spaces; a token without
    '=' is ignored; the first occurrence of a key wins; a value with no digit counts as missing."""
    vals = {k: None for k in KEYS}
    seen = set()
    for tok in payload.split(b" "):
        key, eq, val = tok.partition(b"=")
        if not eq or key not in vals or key in seen:
            continue
        seen.add(key)
        vals[key] = parse_value(val)
    return vals


def fnv_index(j, hist, length):
    h = 2166136261
    for b in [j] + hist[:length + 1]:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return (h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) & 0xFF


class Predictor:
    def __init__(self):
        self.T = [[[0] * NOUT for _ in range(ROWS)] for _ in range(NT)]
        self.bias = [0] * NOUT
        self.trained = 0
        self.stats = [[0, 0, 0, 0] for _ in range(NOUT)]      # tp, fp, fn, tn per outcome
        self.warns = 0
        self.session_break()

    def session_break(self):
        """FPGA start, model commit, '!mark stop ...', eval reset/stop: forget the in-flight state, not the
        learned weights. Pending predictions are dropped untrained (their window was cut short)."""
        self.hist = [0] * HLEN
        self.prev = {k: 0 for k in KEYS}
        self.have_prev = False
        self.pending = []
        self.above = self.below = 0
        self.armed = True

    def step(self, dt_ms, vals):
        """One processed R record. Returns (y list, symbol, idx list, update mask, warned)."""
        if vals[b"mem"] is None:
            return None                                   # not a telemetry record: ignored entirely
        v = {k: (vals[k] if vals[k] is not None else self.prev[k]) for k in KEYS}
        first = not self.have_prev
        dt = 0 if first else dt_ms
        dswp = 0 if first else sat32(v[b"swp"] - self.prev[b"swp"])
        dmem = 0 if first else sat32(v[b"mem"] - self.prev[b"mem"])
        err = (v[b"kerr"] > 0) or (v[b"gerr"] > 0)

        # 1. this record is an outcome for the pending predictions
        ev = (1 if dt >= STALL_MS else 0) | (2 if dswp >= SWAP_BURST else 0) | (8 if err else 0)
        mask = 0
        for e in self.pending:
            e["flags"] |= ev | (4 if v[b"mem"] <= e["mem"] - MEM_DIP else 0)
            e["seen"] += 1
        if self.pending and self.pending[0]["seen"] >= H:
            mask = self.train(self.pending.pop(0))

        # 2. symbol, history, table indices
        s = 3 if v[b"mem"] < MEM_B3 else 2 if v[b"mem"] < MEM_B2 else 1 if v[b"mem"] < MEM_B1 else 0
        s |= (4 if dswp >= SWAP_RISE else 0) | (8 if dmem <= -MEM_FALL else 0)
        s |= (16 if v[b"cpu"] >= CPU_HI else 0) | (32 if v[b"gpu"] >= GPU_HI else 0)
        s |= (64 if dt >= LATE_MS else 0) | (128 if err else 0)
        self.hist = [s] + self.hist[:-1]
        idx = [fnv_index(j, self.hist, L[j]) for j in range(NT)]

        # 3. predict
        y = [self.bias[k] + sum(self.T[j][idx[j]][k] for j in range(NT)) for k in range(NOUT)]
        self.pending.append({"idx": idx, "y": y, "mem": v[b"mem"], "flags": 0, "seen": 0})

        # 4. stall warning
        warned = False
        self.above = self.above + 1 if y[0] >= THETA else 0
        self.below = self.below + 1 if y[0] < 0 else 0
        if self.armed and self.above >= WARN_N:
            warned, self.armed = True, False
            self.warns += 1
        elif not self.armed and self.below >= WARN_N:
            self.armed = True

        self.prev, self.have_prev = v, True
        return y, s, idx, mask, warned

    def train(self, e):
        mask = 0
        for k in range(NOUT):
            t = (e["flags"] >> k) & 1
            pred = 1 if e["y"][k] >= 0 else 0
            st = self.stats[k]
            st[0 if pred and t else 1 if pred else 2 if t else 3] += 1
            if pred != t or abs(e["y"][k]) <= THETA:
                d = POS_STEP if t else -1
                for j in range(NT):
                    w = self.T[j][e["idx"][j]]
                    w[k] = max(-WMAX, min(WMAX, w[k] + d))
                self.bias[k] = max(-WMAX, min(WMAX, self.bias[k] + d))
                mask |= 1 << k
        self.trained += 1
        return mask

    # ---- image: what the firmware keeps on the card (A/B slots) and what !nn put/commit uploads
    def image(self):
        hdr = IMG_MAGIC + struct.pack("<HHHBBI", VERSION, NT, ROWS, NOUT, 0, self.trained)
        hdr += struct.pack("<4b", *self.bias)
        hdr += struct.pack("<16I", *[c for st in self.stats for c in st])
        hdr += struct.pack("<I", self.warns)
        hdr = hdr.ljust(IMG_HDR, b"\0")
        body = bytes((w & 0xFF) for j in range(NT) for r in range(ROWS) for w in self.T[j][r])
        return hdr + body

    @classmethod
    def from_image(cls, img):
        if len(img) != IMG_SIZE or img[:4] != IMG_MAGIC:
            raise ValueError("not a TP01 image of the right size")
        ver, nt, rows, nout, _, trained = struct.unpack_from("<HHHBBI", img, 4)
        if (ver, nt, rows, nout) != (VERSION, NT, ROWS, NOUT):
            raise ValueError(f"image is v{ver} {nt}x{rows}x{nout}, this reference is v{VERSION} {NT}x{ROWS}x{NOUT}")
        p = cls()
        p.trained = trained
        p.bias = list(struct.unpack_from("<4b", img, 16))
        flat = struct.unpack_from("<16I", img, 20)
        p.stats = [list(flat[i:i + 4]) for i in range(0, 16, 4)]
        p.warns = struct.unpack_from("<I", img, 84)[0]
        off = IMG_HDR
        for j in range(NT):
            for r in range(ROWS):
                p.T[j][r] = [b - 256 if b > 127 else b for b in img[off:off + NOUT]]
                off += NOUT
        return p


def nn_field(y):
    return b"nn=" + b",".join(b"%d" % v for v in y)


# ---------------------------------------------------------------- ring replay

ENTRY = re.compile(rb"^([0-9a-fA-F]+) ([RMIXW]) ?(.*)$")


def ring_events(path, hz):
    """Ring dump -> sequence of ('break',) / ('rec', dt_ms, payload), as the firmware would see them."""
    tick_ms = hz // 1000
    prev_c = None
    for line in open(path, "rb"):
        m = ENTRY.match(line.rstrip(b"\n"))
        if not m:
            continue
        c, kind, text = int(m.group(1), 16), m.group(2), m.group(3)
        if kind == b"M" and (text.startswith(b"fpga firmware start") or text == b"stop" or text.startswith(b"stop ")):
            prev_c = None
            yield ("break",)
        elif kind == b"R":
            text = re.sub(rb" nn=[-0-9,]+$", b"", text)      # replaying a ring the firmware already scored
            d = 0 if prev_c is None else c - prev_c
            d32 = INT32_MAX if d > INT32_MAX else d
            if parse_record(text)[b"mem"] is not None:
                prev_c = c
                yield ("rec", d32 // tick_ms, text)


def cmd_replay(a):
    p = Predictor()
    n = 0
    for ev in ring_events(a.ring, a.hz):
        if ev[0] == "break":
            p.session_break()
        elif p.step(ev[1], parse_record(ev[2])) is not None:
            n += 1
    print(f"{n} records, {p.trained} trained predictions, {p.warns} stall warnings")
    for k, name in enumerate(OUT_NAMES):
        tp, fp, fn, tn = p.stats[k]
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        print(f"  {name:7s} happened {tp + fn:5d}/{tp + fp + fn + tn}  predicted {tp + fp:5d}  "
              f"tp={tp} fp={fp} fn={fn}  precision={prec:.2f} recall={rec:.2f}  bias={p.bias[k]}")
    if a.image:
        img = p.image()
        open(a.image, "wb").write(img)
        print(f"image {a.image}: {len(img)} bytes, crc32 {zlib.crc32(img):08x}")


# ---------------------------------------------------------------- test vectors

EDGE_CASES = [
    ("break",),
    ("rec", 1000, b"seq=1 mem=1500 swp=100 cpu=10 gpu=0"),                 # first after a break: dt -> 0
    ("rec", 1000, b"seq=2 mem=1499.99 swp=100.5 cpu=90 gpu=300 kerr=0 gerr=0"),
    ("rec", 1000, b"seq=3 mem=999 swp=109 cpu=89.999 gpu=299"),            # swap burst, bucket 2, fraction cut
    ("rec", 1149, b"seq=4 mem=599 swp=-5 cpu=-0.5 kerr=1"),                # bucket 3, negative values, error
    ("rec", 1150, b"seq=5 mem=1200 mem=1 swp=x cpu=7. gpu=abc"),           # duplicate key: first wins; non-numeric
    ("rec", 1499, b"seq=6 mem=1200 swp=1000000000000 cpu=1e5"),            # saturation; '1e5' parses as 1
    ("rec", 1500, b"seq=7 mem=-.5 gerr=2"),                                # '-.5' -> -50; stall event
    ("rec", 35791, b"seq=8  mem=800  swp=0"),                              # empty tokens; saturated dt
    ("rec", 1000, b"seq=9 hwtest no telemetry"),                           # no mem: skipped
    ("rec", 1000, b"mem=700 swp=0 cpu=100 gpu=100000"),
    ("break",),
    ("rec", 5000, b"mem=700 swp=0"),                                       # dt -> 0 again after the break
]


def storm_cases():
    """Synthetic stretch that makes the stall outcome happen, so the vectors cover W warnings and re-arming:
    a stall storm (every 3rd record 2 s late, memory sinking, swap rising), calm, then a second storm."""
    evs = [("break",)]
    for rep in range(2):
        for i in range(120):
            late = i % 3 == 0
            evs.append(("rec", 2000 if late else 1000,
                        b"seq=%d mem=%d swp=%d cpu=%d gpu=%d kerr=0 gerr=0" % (i, 900 - i * 3, 400 + i * 2, 95, 50)))
        for i in range(60):
            evs.append(("rec", 1000, b"seq=%d mem=2500 swp=100 cpu=5 gpu=0 kerr=0 gerr=0" % (1000 + i)))
    return evs


def cmd_vectors(a):
    p = Predictor()
    out = [f"# tpred v{VERSION} test vectors from {a.ring}: S = '!nn eval <dt_ms> <payload>', B = '!nn eval stop'",
           "# expected reply after '=>'; Z = '!nn eval crc' (crc32 of the scratch image); start with '!nn eval reset'"]

    def emit(ev):
        if ev[0] == "break":
            p.session_break()
            out.append("B")
            return
        dt, payload = ev[1], ev[2]
        r = p.step(dt, parse_record(payload))
        if r is None:
            exp = "I skip"
        else:
            y, s, idx, mask, warned = r
            exp = f"I {nn_field(y).decode()} sym={s:02x} idx={''.join(f'{i:02x}' for i in idx)} upd={mask:x} w={int(warned)}"
        out.append(f"S {dt} {payload.decode()} => {exp}")

    for ev in EDGE_CASES:
        emit(ev)
    n = 0
    for ev in ring_events(a.ring, a.hz):
        emit(ev)
        n += ev[0] == "rec"
        if n >= a.records:
            break
    for ev in EDGE_CASES:
        emit(ev)
    for ev in storm_cases():
        emit(ev)
    out.append(f"Z => I crc={zlib.crc32(p.image()):08x} trained={p.trained} warns={p.warns}")
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"{a.out}: {sum(1 for l in out if l[:1] in 'SBZ')} vectors, final image crc {zlib.crc32(p.image()):08x}")


def cmd_check(a):
    p = Predictor()
    bad = total = 0
    for line in open(a.vec):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        total += 1
        if line == "B":
            p.session_break()
            continue
        cmd, _, exp = line.partition(" => ")
        if cmd == "Z":
            got = f"I crc={zlib.crc32(p.image()):08x} trained={p.trained} warns={p.warns}"
        else:
            _, dt, payload = cmd.split(" ", 2)
            r = p.step(int(dt), parse_record(payload.encode()))
            if r is None:
                got = "I skip"
            else:
                y, s, idx, mask, warned = r
                got = f"I {nn_field(y).decode()} sym={s:02x} idx={''.join(f'{i:02x}' for i in idx)} upd={mask:x} w={int(warned)}"
        if got != exp:
            bad += 1
            if bad <= 5:
                print(f"MISMATCH {cmd[:80]}\n   want {exp}\n   got  {got}")
    print(f"{total} vectors, {bad} mismatches")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("ring")
    r.add_argument("--hz", type=int, default=60_000_000)
    r.add_argument("--image")
    v = sub.add_parser("vectors")
    v.add_argument("ring")
    v.add_argument("out")
    v.add_argument("--hz", type=int, default=60_000_000)
    v.add_argument("--records", type=int, default=3000)
    c = sub.add_parser("check")
    c.add_argument("vec")
    a = ap.parse_args()
    sys.exit({"replay": cmd_replay, "vectors": cmd_vectors, "check": cmd_check}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
