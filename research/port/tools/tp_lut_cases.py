"""Build single-op quantized TP controls and independent CPU references."""
import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

SHAPE = (1, 48, 48, 1)
CASES = {
    "relu": (schema.BuiltinOperator.RELU, (0.125, 0)),
    "abs": (schema.BuiltinOperator.ABS, (0.125, 0)),
    "logistic": (schema.BuiltinOperator.LOGISTIC, (1 / 256, -128)),
    "tanh": (schema.BuiltinOperator.TANH, (1 / 128, 0)),
}


def tensor(name, shape, quantization):
    result = schema.TensorT()
    result.name = name
    result.shape = list(shape)
    result.type = schema.TensorType.INT8
    result.buffer = 0
    result.quantization = schema.QuantizationParametersT()
    scale, zero_point = quantization
    result.quantization.scale = [scale]
    result.quantization.zeroPoint = [zero_point]
    return result


def build(output_dir, name, opcode, output_quantization, shape=SHAPE, input_quantization=(0.125, 0)):
    code = schema.OperatorCodeT()
    code.builtinCode = opcode
    code.deprecatedBuiltinCode = opcode
    code.version = 2

    op = schema.OperatorT()
    op.opcodeIndex, op.inputs, op.outputs = 0, [0], [1]
    graph = schema.SubGraphT()
    graph.tensors = [tensor("input", shape, input_quantization), tensor("output", shape, output_quantization)]
    graph.inputs, graph.outputs, graph.operators = [0], [1], [op]
    model = schema.ModelT()
    model.version = 3
    model.operatorCodes, model.subgraphs, model.buffers = [code], [graph], [schema.BufferT()]

    builder = flatbuffers.Builder(4096)
    builder.Finish(model.Pack(builder), b"TFL3")
    path = output_dir / f"{name}.tflite"
    path.write_bytes(builder.Output())

    cpu = Interpreter(model_path=str(path), num_threads=1,
                      experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    cpu.allocate_tensors()
    # Distribute the 256 distinct inputs across every TP partition.
    inputs = np.resize(np.arange(-128, 128, dtype=np.int8), shape)
    cpu.set_tensor(cpu.get_input_details()[0]["index"], inputs)
    cpu.invoke()
    outputs = cpu.get_tensor(cpu.get_output_details()[0]["index"])[0]
    np.savez(output_dir / f"{name}_reference.npz", input=inputs, output=outputs)
    print(f"{name}: {np.unique(inputs).size} input codes, {np.unique(outputs).size} output codes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, (opcode, quantization) in CASES.items():
        build(args.output_dir, name, opcode, quantization)
    build(args.output_dir, "tanh_affine", *CASES["tanh"],
          shape=(1, 4, 64, 1), input_quantization=(0.005, -17))
