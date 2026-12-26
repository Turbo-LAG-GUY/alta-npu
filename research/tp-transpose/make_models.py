#!/usr/bin/env python3
"""Models for timing Teflon's TP transpose (input) and detranspose (output) on their own. CPU only.

Each case is one 1x1 CONV_2D C -> C at H x W (uint8, npu-bench/make_conv_models.py's weights and scales), in four
layouts. A planar side has an explicit TRANSPOSE, which Teflon folds into its own, so that side's TP job disappears:
  plain      NHWC in, NHWC out    TP transpose + NN + TP detranspose
  inplanar   NCHW in, NHWC out    NN + TP detranspose
  outplanar  NHWC in, NCHW out    TP transpose + NN
  planar     NCHW in, NCHW out    NN only
transpose = plain - inplanar = outplanar - planar; detranspose = plain - outplanar = inplanar - planar.
Each variant gets a CPU reference (.npz, "input" in the variant's layout with batch, "output" without batch) for
npu-shader/teflon_check.py. Every variant is checked on the CPU against the plain model.

usage: make_models.py [--out DIR]
"""
import argparse
import json
import os
import sys

import numpy as np

AI = "/home/jordan/Documents/AI_Projects"
sys.path.insert(0, os.path.join(AI, "npu-bench"))
import make_conv_models as mc  # noqa: E402

# (H, W, C): three at 3.2 MB (channel sweep at fixed size) and one with 112x112's rows but a quarter of the channels
CASES = [(112, 112, 256), (224, 224, 64), (448, 448, 16), (112, 112, 64)]
VARIANTS = {"plain": (False, False), "inplanar": (True, False), "outplanar": (False, True), "planar": (True, True)}


def make_variant(src, dst, in_planar, out_planar):
    """npu_planar.make_planar with each side optional."""
    import flatbuffers
    from ai_edge_litert import schema_py_generated as S

    mdl = S.ModelT.InitFromObj(S.Model.GetRootAsModel(open(src, "rb").read(), 0))
    sg = mdl.subgraphs[0]
    tin, tout = sg.inputs[0], sg.outputs[0]

    def add_tensor(name, shape, ttype, like=None, data=None):
        t = S.TensorT()
        t.name, t.shape, t.type, t.buffer = name, np.array(shape, np.int32), ttype, 0
        if like is not None and like.quantization is not None:
            q = S.QuantizationParametersT()
            q.scale, q.zeroPoint = list(like.quantization.scale), list(like.quantization.zeroPoint)
            t.quantization = q
        if data is not None:
            b = S.BufferT()
            b.data = np.frombuffer(np.asarray(data, np.int32).tobytes(), np.uint8)
            mdl.buffers.append(b)
            t.buffer = len(mdl.buffers) - 1
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    code = S.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = S.BuiltinOperator.TRANSPOSE
    code.version = 1
    mdl.operatorCodes.append(code)
    ti = len(mdl.operatorCodes) - 1

    def transpose(src_t, perm_t, dst_t):
        op = S.OperatorT()
        op.opcodeIndex, op.inputs, op.outputs = ti, [src_t, perm_t], [dst_t]
        op.builtinOptionsType, op.builtinOptions = S.BuiltinOptions.TransposeOptions, S.TransposeOptionsT()
        return op

    ops = list(sg.operators)
    if in_planar:
        a = sg.tensors[tin]
        n, h, w, c = [int(v) for v in a.shape]
        pin = add_tensor("planar_input", (n, c, h, w), a.type, like=a)
        ops = [transpose(pin, add_tensor("perm_to_nhwc", (4,), S.TensorType.INT32, data=[0, 2, 3, 1]), tin)] + ops
        sg.inputs = [pin]
    if out_planar:
        b_ = sg.tensors[tout]
        n, h, w, c = [int(v) for v in b_.shape]
        pout = add_tensor("planar_output", (n, c, h, w), b_.type, like=b_)
        ops = ops + [transpose(tout, add_tensor("perm_to_nchw", (4,), S.TensorType.INT32, data=[0, 3, 1, 2]), pout)]
        sg.outputs = [pout]
    sg.operators = ops
    bld = flatbuffers.Builder(1 << 20)
    bld.Finish(mdl.Pack(bld), b"TFL3")
    with open(dst, "wb") as f:
        f.write(bytes(bld.Output()))


def run_cpu(path, x):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=2)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"]).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    manifest = []
    for (h, w, c) in CASES:
        mc.H, mc.W, mc.C = h, w, c
        stem = f"t{h}x{w}x{c}"
        base = os.path.join(a.out, stem + "_plain.tflite")
        mc.build(base, 1, 1, seed=h * 1000 + c)
        x = np.random.default_rng(c).integers(0, 256, (1, h, w, c), dtype=np.uint8)
        y = run_cpu(base, x)
        for name, (ip, op) in VARIANTS.items():
            path = os.path.join(a.out, f"{stem}_{name}.tflite")
            if name != "plain":
                make_variant(base, path, ip, op)
            xi = np.ascontiguousarray(x.transpose(0, 3, 1, 2)) if ip else x
            yo = np.ascontiguousarray(y.transpose(0, 3, 1, 2)) if op else y
            got = run_cpu(path, xi)
            if not np.array_equal(got, yo):
                raise SystemExit(f"{path}: CPU output differs from the plain model's")
            np.savez(path[:-7] + "_reference.npz", input=xi, output=yo[0])
            manifest.append({"model": os.path.basename(path), "h": h, "w": w, "c": c, "variant": name,
                             "tensor_bytes": h * w * c})
        print(f"{stem}: 4 variants, CPU outputs identical")
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
