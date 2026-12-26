#!/usr/bin/env python3
"""npu_eval.py (2026-12-25): one vision model over a list of pictures, on the CPU or through the Teflon delegate, as
chat/vision.py prepares them; top-5 class indices (0..999) and invoke times to JSON. For vision/npu-ladder.sh (the NPU
runs go through scripts/npu-attempt, with Jordan's OK) and its CPU references (no OK needed).
Usage: AI_Projects/.venv/bin/python vision/npu_eval.py --model KEY --list LIST [--delegate LIB] --out OUT.json [-n N]
  LIST: lines "path<TAB>class" (class -1 = unknown); -n: also time N invokes of the first picture"""
import argparse
import json
import os
import sys
import time

import numpy as np
import ai_edge_litert.interpreter as tfl

sys.path.insert(0, os.path.expanduser("~/alta-npu/chat"))
import vision as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=sorted(V.MODELS))
ap.add_argument("--list", required=True)
ap.add_argument("--delegate", help="libteflon.so path, or 'model' for the model's own (vision.MODELS teflon)")
ap.add_argument("--out", required=True)
ap.add_argument("--builtin", action="store_true", help="CPU with TFLite's builtin kernels instead of XNNPACK")
ap.add_argument("-n", type=int, default=0)
a = ap.parse_args()
m = V.MODELS[a.model]
items = [line.rstrip("\n").split("\t") for line in open(a.list) if line.strip()]
t0 = time.perf_counter()
if a.delegate == "model":
    a.delegate = m.get("teflon", V.TEFLON)
delegates = [tfl.load_delegate(a.delegate)] if a.delegate else []
try:
    if a.builtin and not delegates:
        raise RuntimeError("builtin kernels requested")
    it = tfl.Interpreter(model_path=m["path"], experimental_delegates=delegates, num_threads=4)
    it.allocate_tensors()
except RuntimeError:
    if delegates:
        raise                        # (--builtin, which has no delegate, lands below)
    it = tfl.Interpreter(model_path=m["path"], num_threads=4,
                         experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
load_s = time.perf_counter() - t0
inp, out = it.get_input_details()[0], it.get_output_details()[0]
s_in, z_in = inp["quantization"]
off = 1 if m["background"] else 0


def run(path):
    x, _ = V.preprocess(path, m["size"], m["crop"])
    if inp["dtype"] == np.uint8:
        xin = x[None]
    else:
        xin = np.clip(np.round(x[None].astype(np.float32) / s_in + z_in), -128, 127).astype(inp["dtype"])
    it.set_tensor(inp["index"], xin)
    t = time.perf_counter()
    it.invoke()
    dt = time.perf_counter() - t
    y = it.get_tensor(out["index"]).reshape(-1)
    return y, dt


res, times, raw0 = [], [], None
for path, cls in items:
    y, dt = run(path)
    if raw0 is None:
        raw0 = y.astype(int).tolist()
    top5 = (np.argsort(-y.astype(np.float32))[:5] - off).tolist()
    res.append(dict(path=os.path.basename(path), cls=int(cls), top5=top5))
    times.append(dt)
bench = []
for _ in range(a.n):
    bench.append(run(items[0][0])[1])
known = [r for r in res if r["cls"] >= 0]
summary = dict(model=a.model, file=m["path"], delegate=a.delegate, n=len(res), load_s=round(load_s, 3),
               top1=round(np.mean([r["top5"][0] == r["cls"] for r in known]), 4) if known else None,
               top5=round(np.mean([r["cls"] in r["top5"] for r in known]), 4) if known else None,
               invoke_ms_median=round(1e3 * float(np.median(times)), 2),
               bench_ms_median=round(1e3 * float(np.median(bench)), 2) if bench else None,
               first_raw=raw0)
json.dump(dict(summary=summary, results=res), open(a.out, "w"))
print(json.dumps({k: v for k, v in summary.items() if k != "first_raw"}))
