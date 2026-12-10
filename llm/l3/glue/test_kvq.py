#!/usr/bin/env python3
"""test_kvq.py (2026-12-09, CPU only): jb_kvq.c's encoder vs the numpy simulation's quantizer
(llm/ref/kv_turboquant.py: rotation H diag(s) / 8, Lloyd-Max codebook, norm-corrected fp16 scale), on vectors with an
outlier channel. Uses jb_kvq.c's own sign generator (splitmix64, reimplemented here) and codebooks (lloyd_max, made
symmetric and rounded to halves: kvq_codebook).
Usage: test_kvq.py TEST_KVQ_BINARY"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ref"))
from kv_turboquant import lloyd_max, hadamard  # noqa: E402

M = (1 << 64) - 1


def splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & M
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
    return x ^ (x >> 31)


def signs(l, kh, side):
    s = splitmix(0x6B76710000000000 ^ (l << 20) ^ (kh << 4) ^ side)
    return np.array([-1.0 if (s >> i) & 1 else 1.0 for i in range(64)])


def unpack(kr, vr):
    k = np.zeros(64, int)
    for j in range(16):
        b0, b1, b2 = kr[3 * j], kr[3 * j + 1], kr[3 * j + 2]
        k[j], k[16 + j] = b0 & 63, (b0 >> 6) | ((b1 & 15) << 2)
        k[32 + j], k[48 + j] = (b1 >> 4) | ((b2 & 3) << 4), b2 >> 2
    v = np.zeros(64, int)
    for j in range(32):
        v[j], v[32 + j] = vr[j] & 15, vr[j] >> 4
    ks = np.frombuffer(bytes(kr[48:50]), np.float16)[0]
    vs = np.frombuffer(bytes(vr[32:34]), np.float16)[0]
    return k, v, float(ks), float(vs)


def kvq_codebook(bits):
    """jb_kvq.c's tables: lloyd_max(64, bits) made exactly symmetric and rounded to IEEE half; (centroids, midpoints)"""
    c = np.asarray(lloyd_max(64, bits)[0], np.float64)
    n = len(c)
    m = ((c[n // 2:] - c[:n // 2][::-1]) / 2).astype(np.float16).astype(np.float64)
    c = np.concatenate([-m[::-1], m])
    return c, 0.5 * (c[1:] + c[:-1])


def main():
    exe = sys.argv[1]
    N, L, KV = 3000, 4, 5
    rng = np.random.default_rng(7)
    x = rng.standard_normal((N, 64)).astype(np.float32)
    x[:, 5] *= 8                                 # outlier channel
    x[:, 40] += 3                                # a channel with an offset
    x[::97] = 0                                  # some zero vectors
    H = hadamard(64)
    cb = {0: kvq_codebook(6), 1: kvq_codebook(4)}
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "x.f32"), os.path.join(td, "out.bin")
        x.tofile(fi)
        subprocess.run([exe, "encode", fi, str(N), str(L), str(KV), fo], check=True)
        raw = open(fo, "rb").read()
    rec = 50 + 34 + 4 * 128
    miss = {0: 0, 1: 0}
    serr = {0: 0.0, 1: 0.0}
    derr = {0: 0.0, 1: 0.0}
    for r in range(N):
        o = r * rec
        kr, vr = raw[o:o + 50], raw[o + 50:o + 84]
        dec = np.frombuffer(raw[o + 84:o + rec], np.float32)
        kc, vc, ks, vs = unpack(kr, vr)
        l, kh = (r // KV) % L, r % KV
        for side, codes, sc, d in ((0, kc, ks, dec[:64]), (1, vc, vs, dec[64:])):
            R = H * signs(l, kh, side)[None, :]
            y = R @ x[r].astype(np.float64)
            n = np.linalg.norm(y)
            c, bd = cb[side]
            want = np.searchsorted(bd, y / n) if n > 0 else None
            if n == 0:
                assert sc == 0 and np.all(d == 0), (r, side)
                continue
            nm = int((want != codes).sum())
            miss[side] += nm
            if nm:                                   # a boundary tie (float vs float64 rotation): its scale moves too
                continue
            uh = c[want]
            ref_sc = float(np.float16(n / np.linalg.norm(uh)))
            serr[side] = max(serr[side], abs(sc - ref_sc) / ref_sc)
            ref_x = (uh * ref_sc) @ R
            derr[side] = max(derr[side], float(np.abs(ref_x - d).max() / np.abs(x[r]).max()))
    ok = True
    for side, name in ((0, "keys (6 bits)"), (1, "values (4 bits)")):
        rate = miss[side] / (N * 64)
        good = rate < 1e-4 and serr[side] < 2e-3 and derr[side] < 2e-2
        ok &= good
        print("%-16s code mismatches %d / %d (%.1e); vectors with equal codes: scale max rel diff %.1e, decoded max "
              "diff %.1e  %s" %
              (name, miss[side], N * 64, rate, serr[side], derr[side], "PASS" if good else "FAIL"))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
