#!/usr/bin/env python3
"""Decode diag.py outputs: for every output byte, which input (c, h, w) it came from. CPU only.
usage: analyse.py OUT.npz plain|outplanar
"""
import sys

import numpy as np

z = np.load(sys.argv[1])
layout = sys.argv[2]
C, H, W = 256, 112, 112
c, h, w = (z[k].astype(np.int64) for k in "chw")
if layout == "outplanar":            # NCHW buffer: position (c0, h0, w0)
    c, h, w = c.reshape(C, H, W), h.reshape(C, H, W), w.reshape(C, H, W)
    pc, ph, pw = np.meshgrid(np.arange(C), np.arange(H), np.arange(W), indexing="ij")
else:                                # NHWC buffer: position (h0, w0, c0)
    c, h, w = c.reshape(H, W, C), h.reshape(H, W, C), w.reshape(H, W, C)
    ph, pw, pc = np.meshgrid(np.arange(H), np.arange(W), np.arange(C), indexing="ij")
ok = (c == pc) & (h == ph) & (w == pw)
print(f"{sys.argv[1]}: {ok.mean() * 100:.2f}% of bytes in place; ms", {k: round(float(z[k]), 1) for k in z.files if k.startswith('ms_')})
print("  correct by channel  (first, every 32nd):", [round(float(ok[..., i].mean() if layout == 'plain' else ok[i].mean()), 2) for i in range(0, C, 32)])
print("  correct by row h    (every 16th):       ", [round(float(ok[:, i].mean() if layout == 'outplanar' else ok[i].mean()), 2) for i in range(0, H, 16)])
bad = ~ok
if bad.any():
    idx = np.argwhere(bad)[:6]
    for p in idx:
        p = tuple(p)
        print("  at", p, "got source c,h,w =", int(c[p]), int(h[p]), int(w[p]))
    dc, dh, dw = (c - pc)[bad], (h - ph)[bad], (w - pw)[bad]
    for name, d in (("c", dc), ("h", dh), ("w", dw)):
        vals, cnt = np.unique(d, return_counts=True)
        top = np.argsort(-cnt)[:4]
        print(f"  source-minus-position {name}: most common", [(int(vals[i]), round(cnt[i] / bad.sum(), 3)) for i in top])
