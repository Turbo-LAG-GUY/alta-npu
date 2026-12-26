#!/usr/bin/env python3
"""Identity 1x1 conv models for locating misplaced bytes (CPU only). Output = input exactly:
uint8, zero points 128, weights 255 on the diagonal (scale 1/127, i.e. 1.0) and 128 (0.0) elsewhere, bias 0,
output scale = input scale. Variants plain and outplanar (make_models.make_variant). Writes models/id112x112x256_*.
"""
import os
import sys

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from make_models import make_variant, run_cpu  # noqa: E402

H, W, C = 112, 112, 256


def build(path):
    import flatbuffers
    from ai_edge_litert import schema_py_generated as S
    buffers, tensors = [S.BufferT()], []

    def buf(a):
        b = S.BufferT()
        b.data = np.frombuffer(a.tobytes(), np.uint8)
        buffers.append(b)
        return len(buffers) - 1

    def tensor(name, shape, ttype, scale, zero, b=0):
        t = S.TensorT()
        t.name, t.shape, t.type, t.buffer = name, list(shape), ttype, b
        q = S.QuantizationParametersT()
        q.scale, q.zeroPoint = [float(scale)], [int(zero)]
        t.quantization = q
        tensors.append(t)
        return len(tensors) - 1

    s_in, s_w = 1.0 / 128.0, 1.0 / 127.0
    w = np.full((C, 1, 1, C), 128, np.uint8)
    w[np.arange(C), 0, 0, np.arange(C)] = 255
    U8, I32 = S.TensorType.UINT8, S.TensorType.INT32
    ti = tensor("input", (1, H, W, C), U8, s_in, 128)
    tw = tensor("weights", w.shape, U8, s_w, 128, buf(w))
    tb = tensor("bias", (C,), I32, s_in * s_w, 0, buf(np.zeros(C, np.int32)))
    to = tensor("output", (1, H, W, C), U8, s_in, 128)
    o = S.Conv2DOptionsT()
    o.padding, o.strideW, o.strideH, o.dilationWFactor, o.dilationHFactor = S.Padding.SAME, 1, 1, 1, 1
    o.fusedActivationFunction = S.ActivationFunctionType.NONE
    op = S.OperatorT()
    op.opcodeIndex, op.inputs, op.outputs = 0, [ti, tw, tb], [to]
    op.builtinOptionsType, op.builtinOptions = S.BuiltinOptions.Conv2DOptions, o
    code = S.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = S.BuiltinOperator.CONV_2D
    code.version = 1
    sub = S.SubGraphT()
    sub.tensors, sub.inputs, sub.outputs, sub.operators, sub.name = tensors, [ti], [to], [op], "identity"
    mdl = S.ModelT()
    mdl.version, mdl.operatorCodes, mdl.subgraphs, mdl.buffers = 3, [code], [sub], buffers
    b = flatbuffers.Builder(1 << 20)
    b.Finish(mdl.Pack(b), b"TFL3")
    with open(path, "wb") as f:
        f.write(bytes(b.Output()))


def probes():
    """Inputs whose values are the channel, the row (dims[1]) and the column (dims[2]) of each byte."""
    c = np.broadcast_to(np.arange(C, dtype=np.uint8)[None, None, None, :], (1, H, W, C))
    h = np.broadcast_to(np.arange(H, dtype=np.uint8)[None, :, None, None], (1, H, W, C))
    w = np.broadcast_to(np.arange(W, dtype=np.uint8)[None, None, :, None], (1, H, W, C))
    return {"c": np.ascontiguousarray(c), "h": np.ascontiguousarray(h), "w": np.ascontiguousarray(w)}


if __name__ == "__main__":
    base = os.path.join(D, "models", "id112x112x256_plain.tflite")
    build(base)
    make_variant(base, base.replace("_plain", "_outplanar"), False, True)
    for name, x in probes().items():
        y = run_cpu(base, x)
        yo = run_cpu(base.replace("_plain", "_outplanar"), x)
        print(name, "plain identity", np.array_equal(y, x), "outplanar = NCHW of input",
              np.array_equal(yo, x.transpose(0, 3, 1, 2)))
