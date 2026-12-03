#!/usr/bin/env python3
"""plog.py (2026-12-03): read jb_prefill's --probe-log files (engine 098c2fdd and later; the format is in the engine's
header comment and struct probe_log_hdr) and the JBA1 probe files, and check a log against its probe.

A log is a run of fixed-size records: a 96-byte header, then v = the span's mean state entering the probe's layer
(x / rms(x), the model's basis: exactly the heads' input), D float32. A torn last record (a failed write) is ignored.

    python3 plog.py check LOG PROBE.jba     every record: magic, version, D, and the heads re-run in numpy on v
                                            against the logits the engine logged (float32 C vs float64 numpy)
    python3 plog.py info LOG                counts per tag prefix, size

Library: read(path) -> numpy record array (fields magic version dim layer a b span seq t_ms score ndec gen reserved
tag v: t_ms = CLOCK_MONOTONIC ms, ndec = positions of the span computed by CPU decode steps, gen = GEN count),
jba(path) -> {name: array}, heads(probe) -> {head: (W1, b1, w2, b2)}, logits(heads, V) -> [n, 3]."""
import collections
import os
import sys

import numpy as np

HEADS = ("source", "subject", "support")
HDR = [("magic", "S4"), ("version", "<u4"), ("dim", "<u4"), ("layer", "<i4"), ("a", "<i4"), ("b", "<i4"),
       ("span", "<i4"), ("seq", "<u4"), ("t_ms", "<f8"), ("score", "<f4", (3,)), ("ndec", "<u4"), ("gen", "<u4"),
       ("reserved", "<u4"), ("tag", "S32")]
assert np.dtype(HDR).itemsize == 96
JBA_DT = {0: np.float32, 1: np.float64, 2: np.int32, 3: np.uint16}


def dtype(D):
    return np.dtype(HDR + [("v", "<f4", (D,))])


def read(path, D=None):
    """the log as a read-only memmap (whole records only); D from the first record when not given"""
    size = os.path.getsize(path)
    if size < 96:
        return np.zeros(0, dtype(D or 1))
    if D is None:
        D = int(np.fromfile(path, np.dtype(HDR), 1)[0]["dim"])
    dt = dtype(D)
    n = size // dt.itemsize
    m = np.memmap(path, dt, "r", shape=(n,))
    bad = np.flatnonzero((m["magic"] != b"JBPL") | (m["version"] != 1) | (m["dim"] != D))
    if len(bad):
        raise ValueError("%s: record %d is not a version-1 JBPL record of D %d" % (path, bad[0], D))
    return m


def jba(path):
    """a JBA1 file (glue/export_aux.py, chat/probe_export.py) -> {name: array}"""
    b = open(path, "rb").read()
    assert b[:4] == b"JBA1", path
    out, o = {}, 4
    while o + 80 <= len(b):
        name = b[o:o + 48].rstrip(b"\0").decode()
        dt, nd = np.frombuffer(b, "<u4", 2, o + 48)
        dims = np.frombuffer(b, "<u4", 4, o + 56)[:nd]
        nb = int(np.frombuffer(b, "<u8", 1, o + 72)[0])
        o += 80
        out[name] = np.frombuffer(b, JBA_DT[int(dt)], nb // np.dtype(JBA_DT[int(dt)]).itemsize, o).reshape(
            [int(x) for x in dims])
        o += nb
    return out


def heads(probe):
    """the probe file's three MLP heads (standardization already folded into W1 by probe_export.py)"""
    f = jba(probe) if isinstance(probe, str) else probe
    hid = int(f["cfg"].reshape(-1)[2])
    out = {}
    for h in HEADS:
        out[h] = (f[h + ".w1"].reshape(hid, -1).astype(np.float64), f[h + ".b1"].reshape(-1).astype(np.float64),
                  f[h + ".w2"].reshape(-1).astype(np.float64), float(f[h + ".b2"].reshape(-1)[0]))
    return out


def _erf(x):
    try:
        from scipy.special import erf
        return erf(x)
    except ImportError:
        import math
        return np.vectorize(math.erf)(x)


def logits(hd, V):
    """[n, D] states -> [n, 3] logits, exact GELU like the engine"""
    V = np.asarray(V, np.float64)
    out = np.empty((len(V), len(HEADS)))
    for k, h in enumerate(HEADS):
        W1, b1, w2, b2 = hd[h]
        z = V @ W1.T + b1
        out[:, k] = (0.5 * z * (1 + _erf(z / np.sqrt(2)))) @ w2 + b2
    return out


def check(log, probe, tol=1e-4):
    m = read(log)
    hd = heads(probe)
    if not len(m):
        print("%s: no records" % log)
        return 1
    want = logits(hd, m["v"])
    got = m["score"].astype(np.float64)
    rel = np.abs(want - got) / np.maximum(1.0, np.abs(want))
    seq_ok = bool(np.all(np.diff(m["seq"].astype(np.int64)) != 0))
    ok = rel.max() < tol and np.isfinite(m["v"]).all()
    print("%s: %d records, D %d, layer %d; heads in numpy on the logged states vs the engine's logits: worst rel "
          "%.2e -> %s%s" % (log, len(m), m["dim"][0], m["layer"][0], rel.max(), "PASS" if ok else "FAIL",
                            "" if seq_ok else " (record counter repeats: several engine runs appended)"))
    return 0 if ok else 1


def info(log):
    m = read(log)
    c = collections.Counter(t.decode().split(".")[0] for t in m["tag"])
    print("%s: %d records, %.1f MB; %d tag prefixes, largest: %s" % (log, len(m), os.path.getsize(log) / 1e6, len(c),
                                                                    c.most_common(5)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "info":
        sys.exit(info(sys.argv[2]))
    sys.exit(__doc__)
