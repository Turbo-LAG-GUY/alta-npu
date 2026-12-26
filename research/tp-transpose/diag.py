#!/usr/bin/env python3
"""Run an identity model (make_identity.py) with the c/h/w probe inputs through a delegate and save the raw outputs.
Records, never judges (exit 0 unless something breaks); analyse.py decodes where every byte went.
NPU only via scripts/npu-attempt with Jordan's OK. Without -e it runs on the CPU.
usage: diag.py -m MODEL -o OUT.npz [-e libteflon.so]
"""
import argparse
import os
import sys
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_identity import probes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", required=True)
ap.add_argument("-o", "--out", required=True)
ap.add_argument("-e", "--delegate")
a = ap.parse_args()
steps = os.environ.get("NPU_STEPS_FILE")


def step(msg):
    if steps:
        with open(steps, "a") as f:
            f.write("%.3f %s\n" % (time.monotonic(), msg))
            f.flush()
            os.fsync(f.fileno())


step("start " + (a.delegate or "cpu"))
it = Interpreter(model_path=a.model, experimental_delegates=[load_delegate(a.delegate)] if a.delegate else [],
                 num_threads=2)
it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
res = {}
for name, x in probes().items():
    step("invoke " + name)
    it.set_tensor(inp["index"], x)
    t = time.monotonic()
    it.invoke()
    res["ms_" + name] = np.float64((time.monotonic() - t) * 1000)
    res[name] = it.get_tensor(out["index"]).copy()
    step("done " + name)
np.savez(a.out, **res)
print(a.out, {k: round(float(v), 2) for k, v in res.items() if k.startswith("ms_")})
