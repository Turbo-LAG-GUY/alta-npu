"""Replay the reference predictor from the pretrained image over the ring since the last firmware start and
compare every R entry's nn= field, every W entry, and the live image (by trained count) with the FPGA."""
import re, sys, zlib, collections
sys.path.insert(0, "/home/jordan/alta-npu/fpga/nn")
import tpred
from tpred import Predictor, parse_record, nn_field, ENTRY

ring, img0, live, hz = sys.argv[1], sys.argv[2], sys.argv[3], 60000000
lines = open(ring, "rb").read().split(b"\n")
marker = sys.argv[4].encode() if len(sys.argv) > 4 else b" M fpga firmware start"
start = max(i for i, l in enumerate(lines) if marker in l)
p = Predictor.from_image(open(img0, "rb").read())
p.session_break()
G = open(live, "rb").read()
import os
# RESTORE="boots=17:38438": at that firmware start the FPGA reloaded the card image saved at trained=38438
rs = os.environ.get("RESTORE", "")
restores = {(" M fpga firmware start " + x.split(":")[0] + " ").encode(): int(x.split(":")[1]) for x in rs.split(",") if x}
snaps = {}
g_trained = int.from_bytes(G[12:16], "little")
tick_ms = hz // 1000
prev_c = None
n = mism = 0
y0s = []; ys = collections.defaultdict(list)
w_fpga = []; w_ref = []
last_y = None; img_ok = None; first_mism = []
clock = []
for i in range(start, len(lines)):
    m = ENTRY.match(lines[i].rstrip(b"\r"))
    if not m:
        continue
    c, kind, text = int(m.group(1), 16), m.group(2), m.group(3)
    if kind == b"M" and (text.startswith(b"fpga firmware start") or text == b"stop" or text.startswith(b"stop ")):
        for mk, rt in restores.items():
            if mk in lines[i] + b" ":
                print(f"restart at line {i + 1}: reference trained {p.trained} -> restored {rt} ({'snapshot ok' if rt in snaps else 'NO SNAPSHOT'})")
                p = Predictor.from_image(snaps[rt])
        prev_c = None; p.session_break(); continue
    if kind == b"W":
        w_fpga.append((i, text)); continue
    if kind != b"R":
        continue
    fm = re.search(rb" (nn=[-0-9,]+)$", text)
    body = re.sub(rb" nn=[-0-9,]+$", b"", text)
    vals = parse_record(body)
    if vals[b"mem"] is None:
        continue
    d = 0 if prev_c is None else c - prev_c
    d32 = tpred.INT32_MAX if d > tpred.INT32_MAX else d
    prev_c = c
    r = p.step(d32 // tick_ms, vals)
    y, s, idx, mask, warned = r
    n += 1
    clock.append(c)
    if warned: w_ref.append(i)
    for k in range(4): ys[k].append(y[k])
    if fm is None or fm.group(1) != nn_field(y):
        mism += 1
        if len(first_mism) < 5: first_mism.append((i, fm.group(1) if fm else None, nn_field(y)))
    if p.trained in restores.values():
        snaps[p.trained] = p.image()
    if p.trained == g_trained:
        img_ok = (p.image() == G)
print(f"firmware start at line {start + 1}; {n} R records replayed; nn= mismatches {mism}")
for fmx in first_mism: print("  mismatch", fmx)
print(f"W entries: fpga {len(w_fpga)}, reference {len(w_ref)}")
print(f"live image trained={g_trained} crc {zlib.crc32(G):08x}: reference at that point {'IDENTICAL' if img_ok else 'DIFFERENT' if img_ok is False else 'never reached'}")
print(f"reference now trained={p.trained} warns={p.warns} bias={p.bias}")
for k, name in enumerate(tpred.OUT_NAMES):
    v = sorted(ys[k]); q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
    pos = sum(1 for x in v if x >= 0)
    print(f"  y{k} {name:7s} min {v[0]} p1 {q(.01)} p50 {q(.5)} p99 {q(.99)} max {v[-1]}  y>=0 on {pos} ({100*pos/len(v):.1f}%)  y>={tpred.THETA}: {sum(1 for x in v if x >= tpred.THETA)}")
    tp, fp, fn, tn = p.stats[k]
    print(f"     cumulative tp={tp} fp={fp} fn={fn} tn={tn}")
# record spacing since the start
gaps = sorted((b - a) / hz for a, b in zip(clock, clock[1:]))
print(f"record spacing: p50 {gaps[len(gaps)//2]:.3f}s p99.9 {gaps[int(.999*len(gaps))]:.3f}s max {gaps[-1]:.3f}s; span {(clock[-1]-clock[0])/hz/3600:.2f} h")
