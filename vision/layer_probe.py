#!/usr/bin/env python3
"""layer_probe.py (2026-12-25): find the first NPU layer whose output differs from the CPU's, for a TFLite model.

  cut   IN.tflite OUT.tflite N        CPU: keep operators 0..N-1, the last one's output = the graph output
                                       (MobileNetV4: N=99 stops before the AVGPOOL, so one NPU partition: a second
                                       partition would overwrite the per-operation dump files, which restart at 0)
  ref   MODEL PICTURE OUT.npz         CPU: every tensor of one picture (builtin kernels, all tensors kept)
  npu   MODEL OUT.npz LIB             the NPU job (run it through npu-attempt, in the dump directory, with
                                       ETNA_MESA_DEBUG=ml_msgs,npu_no_batching,dump_shaders): one invoke, saves the output
  cmp   DUMPDIR REF.npz               CPU: each operation's dumped output (mesa-output-NNN-000.bin, written by etnaviv in
                                       npu_no_batching mode) against the CPU tensor it should hold; etnaviv stores int8
                                       tensors +128, and the layout (NHWC or NCHW) is taken from whichever matches better

The operation table (index, TP/NN, input tensor, output tensor) is read from DUMPDIR/stdout.txt (ml_msgs output).
"""
import glob
import os
import re
import sys

import numpy as np


def cut(src, dst, n):
    from ai_edge_litert import schema_py_generated as S
    import flatbuffers
    m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(open(src, "rb").read(), 0))
    sg = m.subgraphs[0]
    sg.operators = sg.operators[:n]
    sg.outputs = [sg.operators[-1].outputs[0]]
    fb = flatbuffers.Builder(1024)
    fb.Finish(m.Pack(fb), file_identifier=b"TFL3")
    open(dst, "wb").write(fb.Output())
    print("kept %d operators, output tensor %d: %s" % (n, sg.outputs[0], dst))


def picture_input(path, model_path):
    sys.path.insert(0, os.path.expanduser("~/alta-npu/chat"))
    import vision as V
    m = V.MODELS["mobilenetv4-medium"]
    x = V.preprocess(path, m["size"], m["crop"])[0].astype(np.int16) - 128   # int8 input, scale 1, zp -128
    return x.astype(np.int8)[None]


def ref(model, picture, out):
    import ai_edge_litert.interpreter as tfl
    it = tfl.Interpreter(model_path=model, experimental_preserve_all_tensors=True,
                         experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    x = picture_input(picture, model)
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    d = {"input": x[0], "output": it.get_tensor(it.get_output_details()[0]["index"])}
    for t in it.get_tensor_details():
        try:
            v = it.get_tensor(t["index"])
        except ValueError:
            continue
        if v.dtype == np.int8 and v.ndim == 4:
            d["t%d" % t["index"]] = v
    np.savez(out, **d)
    print("%d tensors -> %s (output %s)" % (len(d) - 2, out, d["output"].shape))


def npu(model, out, lib):
    import ai_edge_litert.interpreter as tfl
    model, out, lib = (os.path.abspath(x) for x in (model, out, lib))
    os.chdir(os.path.dirname(out))           # etnaviv writes its dumps into the current directory
    r = np.load(out.replace("npu-out", "cpu-ref")) if os.path.exists(out.replace("npu-out", "cpu-ref")) else None
    it = tfl.Interpreter(model_path=model, experimental_delegates=[tfl.load_delegate(lib)])
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], r["input"][None])
    it.invoke()
    y = it.get_tensor(it.get_output_details()[0]["index"])
    np.savez(out, output=y)
    c = r["output"].astype(np.int16)
    print("NPU output %s, max abs diff from the CPU %d, mean %.2f" % (y.shape, np.abs(y.astype(np.int16) - c).max(),
                                                                    np.abs(y.astype(np.int16) - c).mean()))


def table(stdout):
    ops, cur = {}, None
    for line in open(stdout, errors="replace"):
        f = line.split()
        if len(f) >= 4 and f[0].isdigit() and f[1] in ("TP", "NN") and f[2].isdigit() and f[3].isdigit():
            i = int(f[0])
            if i == 0:
                cur = {}
                ops = cur          # the last table printed is the one that ran
            cur[i] = (f[1], int(f[2]), int(f[3]))
    return ops


def compare(dump, refnpz):
    r = np.load(refnpz)
    ops = table(os.path.join(dump, "stdout.txt"))
    first_bad = None
    f = os.path.join(dump, "mesa-input-000-000.bin")
    if os.path.exists(f):           # the picture as etnaviv uploaded it (int8 + 128, NHWC)
        d = np.frombuffer(open(f, "rb").read(), np.uint8)[:r["input"].size].astype(np.int16)
        print("uploaded input: max abs diff %d from the picture + 128" % np.abs(d - (r["input"].astype(np.int16) + 128).ravel()).max())
    print("op  type  in  ->  out   shape            layout  max  mean   <=1      corr")
    for i in sorted(ops):
        typ, tin, tout = ops[i]
        key = "t%d" % tout
        f = os.path.join(dump, "mesa-output-%03d-000.bin" % i)
        if key not in r.files or not os.path.exists(f):
            print("%3d %-4s %4d -> %4d   %s" % (i, typ, tin, tout, "internal tensor" if key not in r.files else "no dump"))
            continue
        c = r[key].astype(np.int16) + 128            # etnaviv's +128 storage
        n = c.size
        d = np.frombuffer(open(f, "rb").read(), np.uint8)
        if d.size < n:
            print("%3d %-4s %4d -> %4d   dump %d bytes < %d" % (i, typ, tin, tout, d.size, n))
            continue
        d = d[:n].astype(np.int16)
        best = None
        for name, flat in (("NHWC", c.ravel()), ("NCHW", c.transpose(0, 3, 1, 2).ravel())):
            diff = np.abs(d - flat)
            s = (diff.mean(), name, diff.max(), (diff <= 1).mean(),
                 np.corrcoef(d, flat)[0, 1] if d.std() and flat.std() else float("nan"))
            best = s if best is None or s[0] < best[0] else best
        mean, name, mx, ok1, corr = best
        # a ReLU output is mostly its zero point, so a dump of zeros can match most bytes: also need the correlation
        bad = ok1 < 0.99 or not (corr > 0.95 or (np.isnan(corr) and mx == 0))
        if bad and first_bad is None:
            first_bad = i
        print("%3d %-4s %4d -> %4d   %-16s %s  %3d  %5.2f  %6.2f%%  %.3f%s" % (
            i, typ, tin, tout, list(r[key].shape), name, mx, mean, 100 * ok1, corr, "  <-- first wrong" if i == first_bad else ""))
    print("first wrong operation: %s" % first_bad)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cut":
        cut(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "ref":
        ref(*sys.argv[2:5])
    elif cmd == "npu":
        npu(*sys.argv[2:5])
    elif cmd == "cmp":
        compare(*sys.argv[2:4])


def iso(dump, model):
    """CPU only: each operation on its own. Its inputs = the NPU's own dumped outputs of the operations that produced
    them; run that one TFLite operator on the CPU; compare with the NPU's output for it. Isolates each layer's own
    error from what earlier layers passed on."""
    import ai_edge_litert.interpreter as tfl
    from ai_edge_litert import schema_py_generated as S
    import flatbuffers
    raw = open(model, "rb").read()
    base = S.ModelT.InitFromObj(S.Model.GetRootAsModel(raw, 0))
    sg0 = base.subgraphs[0]
    opcodes = base.operatorCodes
    names = {v: k for k, v in S.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    prod = {op.outputs[0]: k for k, op in enumerate(sg0.operators)}
    ops = table(os.path.join(dump, "stdout.txt"))
    npu_out = {tout: i for i, (typ, tin, tout) in ops.items()}       # tensor -> lowered op that wrote it
    shape = {k: list(t.shape) for k, t in enumerate(sg0.tensors)}

    def load(t):                     # the NPU's copy of tensor t as int8 NHWC, or None
        i = npu_out.get(t)
        f = os.path.join(dump, "mesa-output-%03d-000.bin" % i) if i is not None else None
        if f is None or not os.path.exists(f) or t >= len(shape):
            return None
        n, h, w, c = shape[t]
        d = np.frombuffer(open(f, "rb").read(), np.uint8)[:n * h * w * c].astype(np.int16) - 128
        nhwc = t in (160, 258)
        return (d.reshape(n, h, w, c) if nhwc else d.reshape(n, c, h, w).transpose(0, 2, 3, 1)).astype(np.int8)

    print("lowered  tflite op                   kernel        out shape          max  mean   <=1      corr")
    for k, op in enumerate(sg0.operators):
        opname = names.get(opcodes[op.opcodeIndex].builtinCode, "?")
        if opname not in ("CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "PAD"):
            continue
        acts = [t for t in op.inputs if t >= 0 and sg0.tensors[t].buffer and
                not (base.buffers[sg0.tensors[t].buffer].data is not None and len(base.buffers[sg0.tensors[t].buffer].data))]
        acts = [t for t in acts if len(shape[t]) == 4]
        xs = [load(t) if t != 0 else None for t in acts]
        y_npu = load(op.outputs[0])
        if y_npu is None or any(x is None for x in xs):
            continue
        m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(raw, 0))
        sg = m.subgraphs[0]
        sg.operators, sg.inputs, sg.outputs = [sg.operators[k]], acts, [op.outputs[0]]
        fb = flatbuffers.Builder(1024)
        fb.Finish(m.Pack(fb), file_identifier=b"TFL3")
        it = tfl.Interpreter(model_content=bytes(fb.Output()),
                             experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        for d, x in zip(it.get_input_details(), xs):
            it.set_tensor(d["index"], x)
        it.invoke()
        y = it.get_tensor(it.get_output_details()[0]["index"]).astype(np.int16)
        diff = np.abs(y - y_npu.astype(np.int16))
        corr = np.corrcoef(y.ravel(), y_npu.ravel())[0, 1] if y.std() and y_npu.std() else float("nan")
        kern = shape[op.inputs[1]][1:3] if opname in ("CONV_2D", "DEPTHWISE_CONV_2D") else ""
        if opname in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            o = op.builtinOptions
            kern = "%dx%d s%d %s" % (kern[0], kern[1], o.strideW, "SAME" if o.padding == S.Padding.SAME else "VALID")
        print("%5s    %3d %-18s %-13s %-18s %3d  %5.2f  %6.2f%%  %.3f%s" % (
            npu_out[op.outputs[0]], k, opname, kern, shape[op.outputs[0]], diff.max(), diff.mean(), 100 * (diff <= 1).mean(),
            corr, "   <-- WRONG" if (diff <= 1).mean() < 0.98 else ""))


if __name__ == "__main__" and sys.argv[1] == "iso":
    iso(sys.argv[2], sys.argv[3])
