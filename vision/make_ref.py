#!/usr/bin/env python3
"""make_ref.py MODEL OUT.npz [IMAGE]: a CPU reference for the offline Teflon harness (research/port/tools/teflon_offline.sh)
and the NPU ladder: the demo photo through the model on the CPU, input as the model takes it, output as it gives it."""
import os
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, os.path.expanduser("~/alta-npu/chat"))
import vision as V  # noqa: E402

model, out = sys.argv[1], sys.argv[2]
image = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/Documents/AI_Projects/npu-demo/models/grace_hopper.bmp")
it = Interpreter(model_path=model, num_threads=4)
it.allocate_tensors()
inp, outd = it.get_input_details()[0], it.get_output_details()[0]
size = int(inp["shape"][1])
crop = next((m["crop"] for m in V.MODELS.values() if m["size"] == size), 0.875)
x, _ = V.preprocess(image, size, crop)
if inp["dtype"] == np.uint8:
    xin = x[None]
else:
    s, z = inp["quantization"]
    xin = np.clip(np.round(x[None].astype(np.float32) / s + z), -128, 127).astype(inp["dtype"])
it.set_tensor(inp["index"], xin)
it.invoke()
np.savez(out, input=xin, output=it.get_tensor(outd["index"]))
print("wrote", out, xin.shape, xin.dtype)
