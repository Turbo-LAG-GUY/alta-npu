#!/usr/bin/env python3
"""probe_export.py (2026-12-03): the topic probe's weights (probe_pc.py fit -> NPZ) as a JBA1 file for jb_prefill
--probe FILE. Three heads, each an MLP on one layer's state (PROBE-PLAN.md):
  source   is this source passage about the question          (mean over the source's tokens in the answer prompt)
  subject  is this reply sentence about the thing asked         (mean over the sentence's tokens)
  support  is everything this reply sentence states in the notes
Input v = mean over a span of x / rms(x), x = the residual entering layer L, in the model's own basis (the engine
turns its rotated rows back with its aux file's Q before the heads). score = w2 . gelu(W1 v + b1) + b2 (a logit; exact
GELU, as torch's default). The training's per-dimension scaling is folded into W1 / b1 here.

File (JBA1, like glue/export_aux.py):
  cfg              i32 [layer, D, hidden, heads]   layer L: the state entering layer L (0-based; = the residual after
                                                   L layers, HF hidden_states[L])
  <head>.w1        f32 [hidden, D]                 head = source, subject, support (in that order in SCORES)
  <head>.b1        f32 [hidden]
  <head>.w2        f32 [hidden]
  <head>.b2        f32 [1]
  check.x          f32 [D]                         a test state (rms 1); check.y f32 [heads] = the scores numpy gives
                                                   with the unfolded weights: jb_prefill --probe-check compares
Usage: probe_export.py PROBE.npz OUT.jba
"""
import os
import struct
import sys

import numpy as np

HEADS = ("source", "subject", "support")
DT = {np.dtype(np.float32): 0, np.dtype(np.float64): 1, np.dtype(np.int32): 2}


def write_jba(path, recs):                               # = glue/export_aux.py's
    with open(path, "wb") as f:
        f.write(b"JBA1")
        for name, a in recs:
            a = np.ascontiguousarray(a)
            dims = list(a.shape) + [1] * (4 - a.ndim)
            f.write(name.encode().ljust(48, b"\0") + struct.pack("<II4IQ", DT[a.dtype], a.ndim, *dims, a.nbytes))
            f.write(a.tobytes())


def gelu(h):
    from math import erf, sqrt
    return 0.5 * h * (1 + np.vectorize(erf)(h / sqrt(2)))


def main():
    src, out = sys.argv[1:3]
    P = dict(np.load(src))
    L = int(P["layer"])
    D = P["source_w1"].shape[1]
    hid = P["source_w1"].shape[0]
    rng = np.random.default_rng(1)
    x = rng.standard_normal(D)
    x /= np.sqrt((x ** 2).mean())
    recs = [("cfg", np.array([L, D, hid, len(HEADS)], np.int32))]
    ys = []
    for h in HEADS:
        mu, sd, w1, b1 = (P["%s_%s" % (h, k)].astype(np.float64) for k in ("mu", "sd", "w1", "b1"))
        w2, b2 = P["%s_w2" % h].astype(np.float64), P["%s_b2" % h].astype(np.float64)
        w1f = w1 / sd[None, :]
        b1f = b1 - w1f @ mu
        recs += [(h + ".w1", w1f.astype(np.float32)), (h + ".b1", b1f.astype(np.float32)),
                 (h + ".w2", w2.astype(np.float32)), (h + ".b2", b2.reshape(1).astype(np.float32))]
        ys.append(float(gelu(((x - mu) / sd) @ w1.T + b1) @ w2 + b2[0]))      # unfolded: checks the fold too
    recs += [("check.x", x.astype(np.float32)), ("check.y", np.array(ys, np.float32))]
    write_jba(out, recs)
    print("wrote %s: layer %d, D %d, hidden %d, heads %s; check scores %s" % (
        out, L, D, hid, ", ".join(HEADS), " ".join("%.4f" % y for y in ys)))


if __name__ == "__main__":
    main()
