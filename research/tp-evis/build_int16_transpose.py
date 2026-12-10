from pathlib import Path
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.interpreter import Interpreter, OpResolverType

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)


def tensor(name, shape, dtype, buffer=0):
    t = S.TensorT()
    t.name, t.shape, t.type, t.buffer = name, list(shape), dtype, buffer
    if dtype == S.TensorType.INT16:
        t.quantization = S.QuantizationParametersT()
        t.quantization.scale, t.quantization.zeroPoint = [0.125], [0]
    return t


for label, shape, perm in (
    ("transpose-int16", (1, 8, 4, 4), (0, 3, 1, 2)),
    ("transpose-int16-reverse", (1, 4, 8, 4), (0, 2, 3, 1)),
):
    code = S.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = S.BuiltinOperator.TRANSPOSE
    code.version = 5
    op = S.OperatorT()
    op.opcodeIndex, op.inputs, op.outputs = 0, [0, 1], [2]
    op.builtinOptionsType = S.BuiltinOptions.TransposeOptions
    op.builtinOptions = S.TransposeOptionsT()
    graph = S.SubGraphT()
    graph.tensors = [
        tensor("input", shape, S.TensorType.INT16),
        tensor("perm", (4,), S.TensorType.INT32, 1),
        tensor("output", tuple(shape[i] for i in perm), S.TensorType.INT16),
    ]
    graph.inputs, graph.outputs, graph.operators = [0], [2], [op]
    perm_buffer = S.BufferT()
    perm_buffer.data = np.array(perm, dtype="<i4").view(np.uint8)
    model = S.ModelT()
    model.version, model.operatorCodes, model.subgraphs, model.buffers = 3, [code], [graph], [S.BufferT(), perm_buffer]
    builder = flatbuffers.Builder(4096)
    builder.Finish(model.Pack(builder), b"TFL3")
    path = root / f"{label}.tflite"
    path.write_bytes(builder.Output())

    x = np.random.default_rng(7120).integers(-32768, 32768, shape, dtype=np.int16)
    x.reshape(-1)[:6] = [-32768, 32767, -257, 257, -1, 0]
    cpu = Interpreter(model_path=str(path), num_threads=1,
                      experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    cpu.allocate_tensors()
    cpu.set_tensor(cpu.get_input_details()[0]["index"], x)
    cpu.invoke()
    ref = cpu.get_tensor(cpu.get_output_details()[0]["index"])
    np.testing.assert_array_equal(ref, x.transpose(perm))
    np.savez(root / f"{label}.npz", input=x, output=ref[0])
    print(label, ref.shape, ref.size)
