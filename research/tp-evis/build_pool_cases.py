"""Build quantized stride-one max-pool models and LiteRT CPU references."""
from pathlib import Path
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def tensor(name, height, width):
    t = S.TensorT()
    t.name, t.shape, t.type, t.buffer = name, [1, height, width, 1], S.TensorType.UINT8, 0
    t.quantization = S.QuantizationParametersT()
    t.quantization.scale, t.quantization.zeroPoint = [0.125], [127]
    return t


def build(root, label, height, width, activation=S.ActivationFunctionType.NONE):
    code = S.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = S.BuiltinOperator.MAX_POOL_2D
    code.version = 1
    op = S.OperatorT()
    op.opcodeIndex, op.inputs, op.outputs = 0, [0], [1]
    op.builtinOptionsType = S.BuiltinOptions.Pool2DOptions
    op.builtinOptions = options = S.Pool2DOptionsT()
    options.padding = S.Padding.VALID
    options.strideH = options.strideW = 1
    options.filterHeight = options.filterWidth = 2
    options.fusedActivationFunction = activation

    graph = S.SubGraphT()
    graph.tensors = [tensor("input", height, width), tensor("output", height - 1, width - 1)]
    graph.inputs, graph.outputs, graph.operators = [0], [1], [op]
    model = S.ModelT()
    model.version, model.operatorCodes, model.subgraphs, model.buffers = 3, [code], [graph], [S.BufferT()]
    builder = flatbuffers.Builder(4096)
    builder.Finish(model.Pack(builder), b"TFL3")
    model_path = root / f"{label}.tflite"
    model_path.write_bytes(builder.Output())
    interpreter = Interpreter(model_path=str(model_path), num_threads=1,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    inputs = np.random.default_rng(7120).integers(0, 256, (1, height, width, 1), dtype=np.uint8)
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], inputs)
    interpreter.invoke()
    result = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]
    np.savez(root / f"{label}.npz", input=inputs, output=result)
    print(f"{label}: {height}x{width}, {result.size} checked outputs")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    build(root, "pool-small", 4, 8)
    build(root, "pool-edge", 16, 63)
    build(root, "pool-relu6", 4, 8, S.ActivationFunctionType.RELU6)
