#!/usr/bin/env python3
"""make_u8_twin.py (2026-12-25, CPU only, nothing here touches the NPU): the uint8 twin of an int8 TFLite model.

Every int8 tensor becomes uint8 with its bytes and zero points +128 (same scales, same int32 biases), as in
research/port/tools/int8nn_models.py. etnaviv stores int8 tensors +128 internally, so the twin should compile to the same
NPU jobs as the int8 model (offline compare: research/port/tools/twin_compare.py) and the twin's CPU output is the int8
output + 128 (checked here on one picture).

Usage: make_u8_twin.py IN.tflite OUT.tflite [PICTURE]
"""
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as S
import flatbuffers

src, dst = sys.argv[1:3]
buf = open(src, "rb").read()
m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(buf, 0))
n = 0
for sg in m.subgraphs:
    for t in sg.tensors:
        if t.type != S.TensorType.INT8:
            continue
        t.type = S.TensorType.UINT8
        q = t.quantization
        if q is not None and q.zeroPoint is not None:
            q.zeroPoint = [int(z) + 128 for z in q.zeroPoint]
        b = m.buffers[t.buffer]
        if b.data is not None and len(b.data):
            b.data = (np.frombuffer(bytes(bytearray(b.data)), np.int8).astype(np.int16) + 128).astype(np.uint8)
        n += 1
fb = flatbuffers.Builder(1024)
fb.Finish(m.Pack(fb), file_identifier=b"TFL3")
open(dst, "wb").write(fb.Output())
print("%d int8 tensors -> uint8: %s" % (n, dst))

if len(sys.argv) > 3:          # CPU check: twin output == int8 output + 128 on one picture
    sys.path.insert(0, "/home/jordan/alta-npu/chat")
    import ai_edge_litert.interpreter as tfl
    import vision as V
    mm = V.MODELS["mobilenetv4-medium"]
    x = V.preprocess(sys.argv[3], mm["size"], mm["crop"])[0].astype(np.int16)  # 0..255 RGB, HWC
    outs = []
    for p, off in ((src, -128), (dst, 0)):
        it = tfl.Interpreter(model_path=p, experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        d = it.get_input_details()[0]
        it.set_tensor(d["index"], (x + off).astype(d["dtype"])[None])
        it.invoke()
        outs.append(it.get_tensor(it.get_output_details()[0]["index"]).astype(np.int16).ravel())
    diff = np.abs(outs[0] + 128 - outs[1]).max()
    print("CPU: twin output - (int8 output + 128): max abs %d, top-1 %d vs %d" % (diff, outs[0].argmax(), outs[1].argmax()))
    sys.exit(0 if diff == 0 else 1)
