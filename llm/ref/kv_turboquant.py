#!/usr/bin/env python3
"""kv_turboquant.py (2026-12-09, CPU only, x86 PC): TurboQuant-style KV cache compression for Alta Chat, step 1 =
quality only. Is a 3-4-bit KV cache good enough for SmolLM2 135M / 1.7B, and which kind?

The fp32 model (smollm.py weights, RMSNorm, RoPE) runs teacher-forced over long texts. Every key and value is
quantized and dequantized right after RoPE, i.e. as it would be when written into the engine's cache, and attention
reads the dequantized copy (the token's own K / V too, as in decode). Measured against the same model with an fp32
cache: KL of the next-token distributions, top-1 agreement, perplexity, per position bucket (causal, so the first
1024 positions of a 4096 run ARE a 1024-token run).

KV formats (one per side, "K/V"; optional "+sN" = the first N positions kept fp16, e.g. the attention sink;
"+rN" = a recent window: each query reads the last N positions, itself included, in fp16, older ones quantized;
"+gN" = KIVI's residual: each query reads its own unfinished group of N positions in fp16):
  f32, f16           f16 = the engine today (JB_KV16=1)
  q8, q4             per vector int8 absmax (8.25 bits); 4-bit per 32-group like llama.cpp q4_0 (4.5 bits)
  rq8, rq4           the same after a randomized Hadamard rotation (mainline llama.cpp's KV rotation + q8_0 / q4_0)
  tqB[n][j][d]       TurboQuant: rotation, fp16 norm, every coordinate of the unit vector -> Lloyd-Max codebook of
                     the coordinate law of a random unit vector, B bits (B + 0.25 bits per value)
                     n = norm-corrected (the stored scale makes |x_hat| = |x|; same storage)
                     j = TurboQuant_prod: (B-1)-bit codebook + 1-bit QJL of the residual (unbiased dot products) +
                         fp16 residual norm (B + 0.5 bits)
                     d = dense random orthogonal rotation instead of the randomized Hadamard
  kcB                per channel over groups of 64 tokens (KIVI keys), asymmetric B bits + fp16 scale / min (B + 0.5)
Usage: kv_turboquant.py MODEL_DIR --texts DIR --tokens 4096 --out FILE.json [--configs a/b,c/d+s4 ...] [--only gpl3]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_CORETYPE", "ZEN")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smollm import SmolLM, Quant  # noqa: E402

DEFAULT_CONFIGS = ("f32/f32 f16/f16 q8/q8 rq8/rq8 rq4/rq4 tq5n/tq5n tq4/tq4 tq4n/tq4n tq3n/tq3n tq3nd/tq3nd "
                   "tq4n/f16 f16/tq4n tq3n/f16 f16/tq3n rq8/tq4n rq8/tq3n tq4n/tq3n tq4n/tq4n+s4 tq3j/tq3n")


# ---------------------------------------------------------------------------------------------------- codebooks
def coord_law(d, grid=400001):
    """Grid + probabilities of one coordinate of a uniform random unit vector in R^d: f(t) ~ (1 - t^2)^((d-3)/2)."""
    t = np.linspace(-1.0, 1.0, grid)[1:-1]
    lf = 0.5 * (d - 3) * np.log1p(-t * t)
    f = np.exp(lf - lf.max())
    return t, f / f.sum()


def lloyd_max(d, bits, iters=3000):
    """MSE-optimal scalar codebook (centroids, boundaries) for coord_law(d) with 2^bits levels."""
    t, f = coord_law(d)
    L = 1 << bits
    c = np.interp((np.arange(L) + 0.5) / L, np.cumsum(f), t)
    for _ in range(iters):
        b = 0.5 * (c[1:] + c[:-1])
        i = np.searchsorted(b, t)
        c2 = np.bincount(i, f * t, L) / np.maximum(np.bincount(i, f, L), 1e-300)
        if np.abs(c2 - c).max() < 1e-13:
            c = c2
            break
        c = c2
    return c, 0.5 * (c[1:] + c[:-1])


def hadamard(d):
    H = np.array([[1.0]])
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(d)


def f16(x):
    return np.asarray(x, np.float16).astype(np.float64)


def f16cast(x):
    return np.asarray(x, np.float16).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- quantizers
class KVFormat:
    """One side's format. __call__(layer, X [T, heads, d] fp32) -> dequantized fp32, same shape."""
    CB = {}
    KC_GROUP = 64     # kcB: tokens per group (one fp16 scale + one fp16 minimum per head, channel and group)

    def __init__(self, spec, d, L, seed):
        self.spec, self.d = spec, d
        s = spec
        self.kind = s
        self.bits = None
        self.rot = None
        self.norm_fix = self.qjl = False
        rng = np.random.default_rng(seed)
        if s.startswith("tq"):
            self.kind = "tq"
            k = 2
            while k < len(s) and s[k].isdigit():
                k += 1
            self.bits = int(s[2:k])
            flags = s[k:]
            assert set(flags) <= set("njd"), spec
            self.norm_fix, self.qjl = "n" in flags, "j" in flags
            self.rot = "dense" if "d" in flags else "had"
            mb = self.bits - (1 if self.qjl else 0)
            assert mb >= 1, spec
            if (d, mb) not in KVFormat.CB:
                KVFormat.CB[(d, mb)] = lloyd_max(d, mb)
            self.c, self.b = KVFormat.CB[(d, mb)]
        elif s in ("rq8", "rq4"):
            self.kind, self.rot = s[1:], "had"
        elif s.startswith("kc"):
            self.kind, self.bits = "kc", int(s[2:])
        else:
            assert s in ("f32", "f16", "q8", "q4") or self.kind == "kc", spec
        self.R = self.S = None
        if self.rot == "had":
            H = hadamard(d)
            self.R = [H * rng.choice([-1.0, 1.0], d)[None, :] for _ in range(L)]     # H @ diag(signs)
        elif self.rot == "dense":
            self.R = []
            for _ in range(L):
                q, r = np.linalg.qr(rng.standard_normal((d, d)))
                self.R.append(q * np.sign(np.diag(r))[None, :])
        if self.qjl:
            self.S = [rng.standard_normal((d, d)) for _ in range(L)]

    def bits_per_value(self):
        d = self.d
        if self.kind == "kc":
            return self.bits + 32.0 / KVFormat.KC_GROUP
        return {"f32": 32.0, "f16": 16.0, "q8": 8 + 16 / d, "q4": 4.5}.get(self.kind) if self.kind != "tq" else \
            self.bits + 16 / d + (16 / d if self.qjl else 0)

    @staticmethod
    def _q8(Y):
        s = f16(np.abs(Y).max(1, keepdims=True) / 127.0)
        s[s == 0] = 1.0
        return np.clip(np.rint(Y / s), -127, 127) * s

    @staticmethod
    def _q4(Y):   # llama.cpp q4_0: blocks of 32, d = signed max / -8, q in [-8, 7]
        B = Y.reshape(Y.shape[0], -1, 32)
        i = np.abs(B).argmax(2)
        mx = np.take_along_axis(B, i[..., None], 2)
        dd = f16(mx / -8.0)
        inv = np.where(dd != 0, 1.0 / np.where(dd == 0, 1.0, dd), 0.0)
        q = np.clip(np.rint(B * inv), -8, 7)
        return (q * dd).reshape(Y.shape)

    def _kc(self, X):
        """per channel over groups of KC_GROUP tokens (KIVI keys): X [T, heads, d], asymmetric B bits"""
        G, L = KVFormat.KC_GROUP, (1 << self.bits) - 1
        out = np.empty_like(X)
        for a in range(0, X.shape[0], G):
            B = X[a:a + G].astype(np.float64)
            lo, hi = f16(B.min(0, keepdims=True)), B.max(0, keepdims=True)
            sc = f16((hi - lo) / L)
            sc[sc == 0] = 1.0
            out[a:a + G] = (np.clip(np.rint((B - lo) / sc), 0, L) * sc + lo).astype(np.float32)
        return out

    def __call__(self, li, X):
        if self.kind == "f32":
            return X
        shp = X.shape
        if self.kind == "kc":
            return self._kc(X)
        Y = X.reshape(-1, self.d).astype(np.float64)
        if self.kind == "f16":
            return f16(Y).astype(np.float32).reshape(shp)
        R = self.R[li] if self.R is not None else None
        if R is not None:
            Y = Y @ R.T                                   # rotated: y = R x (rows)
        if self.kind == "q8":
            Z = self._q8(Y)
        elif self.kind == "q4":
            Z = self._q4(Y)
        else:
            n = np.linalg.norm(Y, axis=1, keepdims=True)
            u = Y / np.where(n == 0, 1.0, n)
            uh = self.c[np.searchsorted(self.b, u)]       # MSE codebook
            if self.qjl:
                r = u - uh
                rn = f16(np.linalg.norm(r, axis=1, keepdims=True))
                S = self.S[li]
                sg = np.where(r @ S.T >= 0, 1.0, -1.0)    # sign(S r)
                uh = uh + np.sqrt(np.pi / 2) / self.d * rn * (sg @ S)
            if self.norm_fix:
                un = np.linalg.norm(uh, axis=1, keepdims=True)
                scale = f16(n / np.where(un == 0, 1.0, un))
            else:
                scale = f16(n)
            Z = uh * scale
        if R is not None:
            Z = Z @ R                                     # back: x_hat = R^T y_hat
        return Z.astype(np.float32).reshape(shp)


class KVConfig:
    def __init__(self, spec, d, L, seed=1234):
        self.spec = spec
        parts = spec.split("+")
        self.sink = self.recent = 0
        for p in parts[1:]:
            if p[0] == "s":
                self.sink = int(p[1:])
            elif p[0] == "r":
                self.recent = int(p[1:])
            elif p[0] == "g":
                self.recent = -int(p[1:])         # negative = group residual (see KVSim.attention)
            else:
                raise ValueError(spec)
        ks, vs = parts[0].split("/")
        self.K = KVFormat(ks, d, L, seed)
        self.V = KVFormat(vs, d, L, seed + 7919)

    def apply(self, side, li, X):
        f = self.K if side == 0 else self.V
        Z = f(li, X)
        if self.sink and f.kind != "f32":
            Z = Z.copy()
            Z[:self.sink] = X[:self.sink].astype(np.float16).astype(np.float32)
        return Z

    def bits(self):
        return 0.5 * (self.K.bits_per_value() + self.V.bits_per_value())


# ---------------------------------------------------------------------------------------------------- model
class KVSim(SmolLM):
    def __init__(self, md):
        super().__init__(md)
        V = self.embed.shape[0]
        self.E = np.concatenate([self.embed.rows(np.arange(a, min(a + 8192, V)))
                                 for a in range(0, V, 8192)]).astype(np.float32)

    def attention(self, q, k, v, blk=512, kf=None, vf=None, recent=0):
        """q [T, H, hd], k / v [T, KV, hd] -> [T, H * hd]; causal, query blocks (no [H, T, T] temporary).
        recent > 0: query t reads keys / values t-recent+1 .. t from kf / vf (the fp16 window), older ones from k / v."""
        T = q.shape[0]
        g = self.H // self.KV
        qh = np.ascontiguousarray(q.transpose(1, 0, 2)) * np.float32(1.0 / np.sqrt(self.hd))

        def heads(k, v):
            return (np.ascontiguousarray(np.repeat(k, g, axis=1).transpose(1, 2, 0)),    # [H, hd, S]
                    np.ascontiguousarray(np.repeat(v, g, axis=1).transpose(1, 0, 2)))    # [H, S, hd]
        kh, vh = heads(k, v)
        if recent:
            kfh, vfh = heads(kf, vf)
        out = np.empty((self.H, T, self.hd), np.float32)
        for a in range(0, T, blk):
            b = min(T, a + blk)
            sc = np.matmul(qh[:, a:b], kh[:, :, :b])                           # [H, blk, b]
            dist = np.arange(a, b)[:, None] - np.arange(b)[None, :]            # t - s
            if recent > 0:
                win = (dist >= 0) & (dist < recent)
            elif recent < 0:                                                   # unfinished group of -recent tokens
                t = np.arange(a, b)[:, None]
                win = (dist >= 0) & (np.arange(b)[None, :] >= (t // -recent) * -recent)
            if recent:
                sc = np.where(win[None], np.matmul(qh[:, a:b], kfh[:, :, :b]), sc)
            sc[:, dist < 0] = -np.inf
            sc -= sc.max(-1, keepdims=True)
            np.exp(sc, out=sc)
            sc /= sc.sum(-1, keepdims=True)
            if recent:
                out[:, a:b] = np.matmul(np.where(win[None], 0, sc), vh[:, :b]) + \
                    np.matmul(np.where(win[None], sc, 0), vfh[:, :b])
            else:
                out[:, a:b] = np.matmul(sc, vh[:, :b])
        return out.transpose(1, 0, 2).reshape(T, self.H * self.hd)

    def forward_kv(self, ids, cfg):
        T = len(ids)
        pos = np.arange(T)
        fp = Quant("fp32")
        x = self.embed.rows(np.asarray(ids))
        for li, d in enumerate(self.layers):
            a = self.rms(x, d["ln1"])
            q, k, v = (fp.linear("", a, d[n]) for n in "qkv")
            q = self.rope(q.reshape(T, self.H, self.hd), pos)
            k = self.rope(k.reshape(T, self.KV, self.hd), pos)
            v = v.reshape(T, self.KV, self.hd)
            kq, vq = cfg.apply(0, li, k), cfg.apply(1, li, v)
            if cfg.recent:
                att = self.attention(q, kq, vq, kf=f16cast(k), vf=f16cast(v), recent=cfg.recent)
            else:
                att = self.attention(q, kq, vq)
            x = x + fp.linear("", att, d["o"])
            a = self.rms(x, d["ln2"])
            gt, up = fp.linear("", a, d["gate"]), fp.linear("", a, d["up"])
            x = x + fp.linear("", (gt / (1.0 + np.exp(-gt)) * up).astype(np.float32), d["down"])
        x = self.rms(x, self.norm)
        return logprobs(x, self.E)


def logprobs(x, E, blk=512):
    out = np.empty((x.shape[0], E.shape[0]), np.float32)
    for a in range(0, x.shape[0], blk):
        z = (x[a:a + blk] @ E.T).astype(np.float64)
        z -= z.max(-1, keepdims=True)
        out[a:a + blk] = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return out


def compare(ref, lp, ids, buckets):
    tgt = np.asarray(ids[1:])
    res = {}
    kl = np.empty(len(ids))
    for a in range(0, len(ids), 512):
        r = ref[a:a + 512].astype(np.float64)
        kl[a:a + 512] = (np.exp(r) * (r - lp[a:a + 512])).sum(1)
    top = ref.argmax(1) == lp.argmax(1)
    nll = -lp[np.arange(len(tgt)), tgt].astype(np.float64)
    for lo, hi in buckets:
        hi = min(hi, len(ids))
        if lo >= hi:
            continue
        res["%d-%d" % (lo, hi)] = {"kl": float(kl[lo:hi].mean()), "kl_p99": float(np.percentile(kl[lo:hi], 99)),
                                   "top1": float(top[lo:hi].mean()),
                                   "ppl": float(np.exp(nll[lo:min(hi, len(tgt))].mean()))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--texts", required=True, help="dir of NAME.txt files (token ids are taken from the start)")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma list of text names (default: every NAME.txt in --texts)")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    md = os.path.abspath(a.model)
    tok = Tokenizer.from_file(md + "/tokenizer.json")
    t0 = time.monotonic()
    m = KVSim(md)
    cfgs = [KVConfig(s, m.hd, m.L) for s in a.configs.replace(",", " ").split()]
    # codebook sanity: E|u - u_hat|^2 per unit vector (TurboQuant paper, Thm 1: ~.36 .117 .03 .009 for b = 1..4)
    cb = {}
    for (d, b), (c, bd) in sorted(KVFormat.CB.items()):
        u = np.random.default_rng(0).standard_normal((20000, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        cb["d%d_b%d" % (d, b)] = {"mse": float(((u - c[np.searchsorted(bd, u)]) ** 2).sum(1).mean()),
                                  "centroids": [float(x) for x in c]}
        print("codebook d=%d b=%d: E|u-u_hat|^2 = %.4f" % (d, b, cb["d%d_b%d" % (d, b)]["mse"]), flush=True)
    buckets = [(0, 1024), (1024, 2048), (2048, 4096), (0, a.tokens)]
    out = {"model": os.path.basename(md), "tokens": a.tokens, "layers": m.L, "kv_heads": m.KV, "head_dim": m.hd,
           "codebooks": cb, "texts": {}, "bits": {c.spec: c.bits() for c in cfgs}}
    names = a.only.split(",") if a.only else sorted(f[:-4] for f in os.listdir(a.texts) if f.endswith(".txt"))
    for tn in names:
        ids = tok.encode(open(os.path.join(a.texts, tn + ".txt"), errors="replace").read(),
                         add_special_tokens=False).ids[:a.tokens]
        assert len(ids) == a.tokens, (tn, len(ids))
        t1 = time.monotonic()
        ref = m.forward_kv(ids, KVConfig("f32/f32", m.hd, m.L))
        print("%s: fp32 reference %.1f s" % (tn, time.monotonic() - t1), flush=True)
        out["texts"][tn] = {}
        for c in cfgs:
            if c.spec == "f32/f32":
                out["texts"][tn][c.spec] = compare(ref, ref, ids, buckets)
                continue
            t1 = time.monotonic()
            r = compare(ref, m.forward_kv(ids, c), ids, buckets)
            out["texts"][tn][c.spec] = r
            full = r["0-%d" % a.tokens]
            print("%-8s %-16s %5.2f bits  KL %.2e  top-1 %.2f%%  ppl %.3f  (%.0f s)" %
                  (tn, c.spec, c.bits(), full["kl"], 100 * full["top1"], full["ppl"], time.monotonic() - t1),
                  flush=True)
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
    out["seconds"] = time.monotonic() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
