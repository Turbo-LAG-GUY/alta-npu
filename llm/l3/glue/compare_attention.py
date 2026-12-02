#!/usr/bin/env python3
"""compare_attention.py (2026-12-02, CPU only): jbg_attention of two libjbglue builds, bit for bit, on random inputs at
awkward shapes (chunks that are not a multiple of 8 tokens, odd key counts, grouped heads as the 135M, up to 1025 keys),
and jbg_attention_c reading the first rows from an fp16 / float cache = jbg_attention on the same rows widened first.
Usage: compare_attention.py OLD.so NEW.so            (OLD without jbg_attention_c: only the first part)"""
import ctypes as C
import sys

import numpy as np

_f = C.POINTER(C.c_float)


def lib(path):
    l = C.CDLL(path)
    l.jbg_attention.argtypes = [_f, _f, _f, _f] + [C.c_int] * 6
    if hasattr(l, "jbg_attention_c"):
        l.jbg_attention_c.argtypes = [_f, _f, _f, _f] + [C.c_int] * 6 + [C.c_void_p, C.c_void_p] + [C.c_int] * 3
    return l


def p(a):
    return a.ctypes.data_as(_f)


def attn(l, q, k, v, q0):
    T, H, hd = q.shape
    S, KV, _ = k.shape
    out = np.empty((T, H * hd), np.float32)
    l.jbg_attention(p(q), p(k), p(v), p(out), T, S, q0, H, KV, hd)
    return out


def main():
    old, new = lib(sys.argv[1]), lib(sys.argv[2])
    rng = np.random.default_rng(5)
    shapes = [  # T, S, q0, H, KV, hd
        (256, 257, 1, 32, 32, 64), (256, 557, 301, 32, 32, 64), (256, 1025, 769, 32, 32, 64),
        (200, 201, 1, 9, 3, 64), (13, 40, 27, 9, 3, 64), (7, 8, 1, 32, 32, 64), (256, 513, 257, 9, 3, 64),
        (31, 1000, 969, 32, 32, 64)]
    ok = True
    for T, S, q0, H, KV, hd in shapes:
        q = rng.standard_normal((T, H, hd)).astype(np.float32) * 2
        k = rng.standard_normal((S, KV, hd)).astype(np.float32) * 2
        v = rng.standard_normal((S, KV, hd)).astype(np.float32)
        a, b = attn(old, q, k, v, q0), attn(new, q, k, v, q0)
        same = a.tobytes() == b.tobytes()
        ok &= same
        print("T %4d S %5d q0 %4d H %2d KV %2d: %s" % (T, S, q0, H, KV, "bit-identical" if same else
                                                       "DIFFERENT (%d of %d)" % ((a != b).sum(), a.size)))
        if not hasattr(new, "jbg_attention_c"):
            continue
        for f16 in (1, 0):                         # the first npre rows from a cache layer [KV][cap][hd]
            npre, cap = q0, S + 5
            kh = (k.astype(np.float16) if f16 else k).copy()
            vh_ = (v.astype(np.float16) if f16 else v).copy()
            kw, vw = k.copy(), v.copy()            # the widened rows jbg_attention gets
            kw[:npre] = kh[:npre].astype(np.float32)
            vw[:npre] = vh_[:npre].astype(np.float32)
            dt = np.float16 if f16 else np.float32
            kc = np.zeros((KV, cap, hd), dt)
            vc = np.zeros((KV, cap, hd), dt)
            kc[:, :npre] = kh[:npre].transpose(1, 0, 2)
            vc[:, :npre] = vh_[:npre].transpose(1, 0, 2)
            kz, vz = kw.copy(), vw.copy()
            kz[:npre] = np.nan                     # rows the fused call must not read from k / v
            vz[:npre] = np.nan
            out = np.empty((T, H * hd), np.float32)
            new.jbg_attention_c(p(q), p(kz), p(vz), p(out), T, S, q0, H, KV, hd, kc.ctypes.data, vc.ctypes.data,
                                cap, f16, npre)
            ref = attn(new, q, kw, vw, q0)
            same = out.tobytes() == ref.tobytes()
            ok &= same
            print("    from a %s cache (%d rows): %s" % ("fp16" if f16 else "float", npre, "bit-identical" if same
                                                     else "DIFFERENT (%d of %d)" % ((out != ref).sum(), out.size)))
    print("ATTENTION IDENTICAL" if ok else "ATTENTION DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
