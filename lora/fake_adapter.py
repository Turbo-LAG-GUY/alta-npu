#!/usr/bin/env python3
"""fake_adapter.py (2026-12-02, planner LoRA step 4, CPU only): a random q / v LoRA in PEFT's file format for the
135M, to test the engine's side-path wiring where the 1.7B's CPU reference doesn't fit in the board's memory.
Random A [r, D] ~ N(0, 1/D) (A x ~ N(0, 1) for a normalized x), B scaled so the delta's output is RATIO x the
weight's typical output (per target, from the real weights): a strong, visible change, not a trained skill.
Usage: fake_adapter.py MODEL_DIR OUT_DIR [--rank 8] [--ratio 0.5] [--seed 7]
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

REF = os.path.expanduser("~/alta-npu/llm/ref")


def write_safetensors(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, np.float32).tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.argv = [sys.argv[0], os.path.abspath(a.model)]
    sys.path.insert(0, REF)
    from smollm import SmolLM, _w
    m = SmolLM(a.model)
    rng = np.random.default_rng(a.seed)
    r, alpha = a.rank, 2 * a.rank
    s = alpha / r
    t = {}
    for li, d in enumerate(m.layers):
        for n, hf in (("q", "q_proj"), ("v", "v_proj")):
            W = _w(d[n]) * d["ln1"]                         # the weight as it sees a normalized x
            typ = float(np.sqrt((W.astype(np.float64) ** 2).sum(1).mean()))   # rms output for x ~ N(0, I)
            A = rng.standard_normal((r, m.D)).astype(np.float32) / np.sqrt(m.D)
            B = rng.standard_normal((W.shape[0], r)).astype(np.float32)
            dl = (s * B.astype(np.float64) @ A) * d["ln1"]   # the delta as it sees a normalized x
            B *= np.float32(a.ratio * typ / np.sqrt((dl ** 2).sum(1).mean()))
            p = "base_model.model.model.layers.%d.self_attn.%s." % (li, hf)
            t[p + "lora_A.weight"], t[p + "lora_B.weight"] = A, B
    os.makedirs(a.out, exist_ok=True)
    write_safetensors(os.path.join(a.out, "adapter_model.safetensors"), t)
    json.dump({"r": r, "lora_alpha": alpha, "target_modules": ["q_proj", "v_proj"], "lora_dropout": 0.0,
               "use_rslora": False, "use_dora": False, "bias": "none", "peft_type": "LORA",
               "note": "random test adapter (lora/fake_adapter.py), ratio %g seed %d" % (a.ratio, a.seed)},
              open(os.path.join(a.out, "adapter_config.json"), "w"), indent=1)
    print("wrote %s: %d layers, q / v rank %d, delta ~%g x the weight's output" % (a.out, m.L, r, a.ratio))


if __name__ == "__main__":
    main()
