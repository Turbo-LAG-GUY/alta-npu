#!/usr/bin/env python3
"""export_adapter.py (2026-12-02, planner LoRA step 4, CPU only): a PEFT LoRA -> the engine's side-path file.

jb_prefill runs the model in a rotated basis (llm/ref rotate(): the norm weight folded into the weights, residual
rotation Q on the input side, per-head Hadamard R on v's output rows). The LoRA stays low-rank and in float beside
the qkv step, so its factors are rotated like the weight they belong to:
  dW = s B A (s = alpha / r)   ->   A' = Q.right(A * ln1)   [r, D]   (q, k and v share the input transform)
                                    B' = s B                [n, r]   (q, k: rows unchanged)
                                    B' = s Rv.rows_t(B)     [n, r]   (v: the per-head rotation of v's rows)
so B' A' = the rotated full delta that sim_check.py used (checked here for every layer and target).
The engine adds  y[qkv rows] += B' (A' x)  to the qkv step's dequantized output, x = the step's float input (the
normalized residual, before 8-bit quantization), before RoPE; the same on the CPU decode path.

File (JBA1, like glue/export_aux.py):
  cfg      i32 [L, D, H, KV, hd, R]        R = sum of the ranks (rows of each layer's A)
  ranks    i32 [3]                         rank of q, k, v (0: not adapted)
  Q        f32 [D] or [D, D]               the residual rotation (signs, or the dense matrix: as the aux file has it;
                                           the engine checks it against its aux)
  A.<l>    f32 [R, D]                      A'_q; A'_k; A'_v stacked
  B.<l>.<t> f32 [n_t, r_t]                 t = q, k, v (present targets only)
  check.x  f32 [D]                         a test input; check.y.<l> f32 [(H + 2 KV) hd] = rotated full delta @ x,
                                           for jb_prefill --lora-check (the C side path against this file)
Only qkv targets for now (q_proj, k_proj, v_proj); an adapter on o / gate / up / down is refused.
Usage: export_adapter.py ADAPTER_DIR MODEL_DIR PACK_DIR AUX_JBA OUT_JBA
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.expanduser("~/alta-npu/llm/ref")
GLUE = os.path.expanduser("~/alta-npu/llm/l3/glue")
TARGETS = ("q", "k", "v")
PEFT = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj"}
OTHER = ("o_proj", "gate_proj", "up_proj", "down_proj")


def read_safetensors(path):
    """numpy-only reader (the board's venv has no safetensors package)"""
    dt = {"F32": np.float32, "F16": np.float16, "BF16": None}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if v["dtype"] == "BF16":
                arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dt[v["dtype"]]).astype(np.float32)
            out[k] = arr.reshape(v["shape"])
    return out


def read_jba(path):
    recs = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"JBA1"
        while True:
            h = f.read(80)
            if len(h) < 80:
                break
            name = h[:48].rstrip(b"\0").decode()
            dtype, ndim, d0, d1, d2, d3, nbytes = struct.unpack("<II4IQ", h[48:])
            data = f.read(nbytes)
            if name == "Q":
                recs[name] = np.frombuffer(data, np.float32).reshape([d0, d1, d2, d3][:ndim])
    return recs


def main():
    ad, MD, PD, AUX, OUT = sys.argv[1:6]
    sys.argv = [sys.argv[0], os.path.abspath(MD)]     # l2g_outliers reads MODEL_DIR at import
    sys.path.insert(0, REF)
    sys.path.insert(0, GLUE)
    import l2g_outliers as G
    from smollm import SmolLM
    from export_aux import write_jba
    cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
    bad = [t for t in cfg["target_modules"] if any(t.endswith(o) for o in OTHER)]
    if bad:
        sys.exit("adapter targets %s: the engine's side path covers q / k / v only" % bad)
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("bias", "none") != "none":
        sys.exit("DoRA / rsLoRA / LoRA biases are not supported")
    s = cfg["lora_alpha"] / cfg["r"]
    t = read_safetensors(os.path.join(ad, "adapter_model.safetensors"))
    m = SmolLM(MD)
    what = G.rotate(m, m.layers)
    man = json.load(open(os.path.join(PD, "manifest.json")))
    assert what == man["rotation"], (what, man["rotation"])
    Q = m.post_embed.__self__
    auxQ = read_jba(AUX)["Q"]
    mine = (Q.s if Q.pow2 else Q.Q).astype(np.float32)    # randomized-Hadamard signs [D] or a dense matrix [D, D]
    assert mine.shape == auxQ.shape and np.array_equal(mine, auxQ), "rotation differs from the engine's aux"
    L, D, H, KV, hd = m.L, m.D, m.H, m.KV, m.hd
    oc = (H + 2 * KV) * hd
    rows = {"q": (0, H * hd), "k": (H * hd, KV * hd), "v": ((H + KV) * hd, KV * hd)}
    key = "base_model.model.model.layers.%d.%s.lora_%s.weight"
    ranks = [t[key % (0, PEFT[n], "A")].shape[0] if key % (0, PEFT[n], "A") in t else 0 for n in TARGETS]
    R = sum(ranks)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(D).astype(np.float32)
    x /= np.sqrt((x.astype(np.float64) ** 2).mean())
    recs = [("cfg", np.array([L, D, H, KV, hd, R], np.int32)), ("ranks", np.array(ranks, np.int32)),
            ("Q", auxQ.copy()), ("check.x", x)]
    worst = 0.0
    for li in range(L):
        lay = m.layers[li]
        # Rv: the per-head rotation inside the v lambda (rotate() keeps it local); checked below via the full delta
        fv = dict(zip(lay["v"].__code__.co_freevars, (c.cell_contents for c in lay["v"].__closure__)))
        Rv = fv["Rv"]
        As, y = [], np.zeros(oc, np.float64)
        for n, r in zip(TARGETS, ranks):
            if not r:
                continue
            A = t[key % (li, PEFT[n], "A")]
            B = t[key % (li, PEFT[n], "B")]
            assert A.shape == (r, D) and B.shape == (rows[n][1], r), (n, A.shape, B.shape)
            Ar = lay["q"](W=A)                            # Q.right(A * ln1): the input transform of q / k / v
            Br = (s * B).astype(np.float32)
            if n == "v":
                Br = Rv.rows_t(Br)
            Br = np.ascontiguousarray(Br, np.float32)
            full = lay[n](W=(s * B) @ A)                  # what sim_check.py added: the rotated full delta
            err = np.abs(Br @ Ar - full).max() / max(np.abs(full).max(), 1e-12)
            worst = max(worst, err)
            assert err < 1e-4, (li, n, err)
            As.append(Ar)
            recs.append(("B.%d.%s" % (li, n), Br))
            o0, nn = rows[n]
            y[o0:o0 + nn] += full.astype(np.float64) @ x
        recs.append(("A.%d" % li, np.ascontiguousarray(np.concatenate(As), np.float32)))
        recs.append(("check.y.%d" % li, y.astype(np.float32)))
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    write_jba(OUT, recs)
    print("%s: %d layers, ranks q/k/v %s (R %d), scale %.3g; factored vs full rotated delta: max rel err %.2e"
          % (os.path.basename(ad.rstrip("/")), L, ranks, R, s, worst))


if __name__ == "__main__":
    main()
