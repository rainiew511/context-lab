"""Make an 8-bit or 4-bit version of an exported Context Lab model in models/, by rounding its weights.

Every weight that multiplies, in the layers, the output layer and the logit lens, is rounded with ONNX Runtime's weight
quantizer (its DefaultWeightOnlyQuantizer, the rounding behind MatMulNBitsQuantizer): symmetrically, in groups of 32
numbers along the dimension a multiplication adds up, which share one scale, to 256 or 16 levels. Nothing is trained
again. The token lookup, and GPT-2's position lookup, keep their tables, since the browser's CPU backend can't read a
rounded lookup. The output layer and the lens read one rounded copy of the word table, so the lens's last row stays
equal to the logits.

The 4-bit file uses ONNX Runtime's MatMulNBits operator, as MatMulNBitsQuantizer writes it. The 8-bit file stores the
same rounded weights as 8-bit integers, each turned back into float32 by a Cast, a Mul by its group's scale and a Reshape
in front of a plain MatMul: in Chrome on WebGPU, MatMulNBits with 8 bits took 272 ms for GPT-2 at 256 tokens, and this
took 98 ms with ConstantFolding turned off, which the page does for this file (29 December).

The weights are rounded one at a time, so the build needs about as much memory as the model file, not the 31.9 GB that
handing Qwen's whole model to MatMulNBitsQuantizer took (29 December).

Usage:
    uv run tools/quantize.py gpt2 8
    uv run tools/quantize.py gpt2 4
    uv run tools/quantize.py qwen3-base 8
    uv run tools/quantize.py qwen3-base 4
"""

import argparse
import hashlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, DefaultWeightOnlyQuantizer

from export import LENS_OUTPUT_NAME, MODELS, MODELS_DIRECTORY

GROUP_SIZE = 32


def rounded_path(model_key, bits):
    return MODELS_DIRECTORY / f"{model_key}-{bits}bit.onnx"


def prune(model):
    """Drop the nodes whose outputs nothing reads, and the initializers no node reads."""
    graph = model.graph
    graph_outputs = {output.name for output in graph.output}
    while True:
        read = {value for node in graph.node for value in node.input} | graph_outputs
        kept = [node for node in graph.node if any(output in read for output in node.output)]
        if len(kept) == len(graph.node):
            break
        del graph.node[:]
        graph.node.extend(kept)
    read = {value for node in graph.node for value in node.input}
    kept_initializers = [initializer for initializer in graph.initializer if initializer.name in read]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)


def constant_weight(node, initializers, producers):
    """The initializer a MatMul or Gemm multiplies by, directly or through a Cast; None for anything else."""
    if node.op_type not in ("MatMul", "Gemm") or len(node.input) < 2:
        return None
    source = node.input[1]
    if source in producers and producers[source].op_type == "Cast":
        source = producers[source].input[0]
    return source if source in initializers and len(initializers[source].dims) == 2 else None


class Rounder:
    """Rounds one float32 weight [K, N] (K summed, N outputs) at a time and writes the nodes that multiply by it."""

    def __init__(self, bits):
        self.bits = bits
        self.quantizer = DefaultWeightOnlyQuantizer(DefaultWeightOnlyQuantConfig(block_size=GROUP_SIZE, is_symmetric=True, bits=bits))
        self.made = {}

    def multiply(self, graph, activations, weight, name, output, node_name):
        """Nodes computing activations × the rounded weight into output; the weight is rounded the first time its name
        is seen, and later calls with the same name reuse it. In 8 bits, the float32 weight the Cast, Mul and Reshape
        make is called <name>.rounded, so it never shares a name with the original weight or the Cast in front of it."""
        rounded = f"{name}.rounded"
        if name not in self.made:
            rows, columns = weight.shape
            packed, scales, _ = self.quantizer.qbits_block_quant(weight)
            if self.bits == 4:
                graph.initializer.extend([numpy_helper.from_array(packed, f"{name}_Q4"), numpy_helper.from_array(scales, f"{name}_scales")])
                self.made[name] = {"K": rows, "N": columns}
                prefix = []
            else:
                groups = packed.shape[1]
                integers = (packed.astype(np.int16) - 128).astype(np.int8).reshape(columns, groups, GROUP_SIZE).transpose(1, 2, 0)
                group_scales = scales.reshape(columns, groups).T.reshape(groups, 1, columns)
                graph.initializer.extend([
                    numpy_helper.from_array(np.ascontiguousarray(integers), f"{rounded}.integers"),
                    numpy_helper.from_array(np.ascontiguousarray(group_scales, dtype=np.float32), f"{rounded}.scales"),
                    numpy_helper.from_array(np.array([groups * GROUP_SIZE, columns], dtype=np.int64), f"{rounded}.shape"),
                ])
                if groups * GROUP_SIZE != rows:
                    sys.exit(f"{name}: {rows} rows aren't a whole number of groups of {GROUP_SIZE}")
                self.made[name] = {}
                prefix = [
                    helper.make_node("Cast", [f"{rounded}.integers"], [f"{rounded}.as_float"], name=f"{rounded}/cast", to=TensorProto.FLOAT),
                    helper.make_node("Mul", [f"{rounded}.as_float", f"{rounded}.scales"], [f"{rounded}.scaled"], name=f"{rounded}/scale"),
                    helper.make_node("Reshape", [f"{rounded}.scaled", f"{rounded}.shape"], [rounded], name=f"{rounded}/reshape"),
                ]
        else:
            prefix = []
        if self.bits == 4:
            sizes = self.made[name]
            node = helper.make_node(
                "MatMulNBits", [activations, f"{name}_Q4", f"{name}_scales"], [output], name=node_name, domain="com.microsoft",
                K=sizes["K"], N=sizes["N"], bits=4, block_size=GROUP_SIZE,
            )
        else:
            node = helper.make_node("MatMul", [activations, rounded], [output], name=node_name)
        return prefix + [node]


def float32_weight(node, source, initializers):
    """The weight a MatMul or Gemm multiplies by, as float32 [K, N]."""
    weight = numpy_helper.to_array(initializers[source]).astype(np.float32)
    attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}
    if attributes.get("alpha", 1.0) != 1.0 or attributes.get("beta", 1.0) != 1.0 or attributes.get("transA", 0) != 0:
        sys.exit(f"{node.name}: a Gemm with other attributes than a plain multiplication: {attributes}")
    return np.ascontiguousarray(weight.T) if attributes.get("transB", 0) == 1 else weight


def main():
    parser = argparse.ArgumentParser(description="Make an 8-bit or 4-bit version of an exported Context Lab model.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("bits", type=int, choices=(8, 4))
    arguments = parser.parse_args()
    source_path = MODELS_DIRECTORY / f"{arguments.model}.onnx"
    if not source_path.exists():
        sys.exit(f"{source_path.name} is missing; run tools/export.py {arguments.model} first.")
    model = onnx.load(str(source_path))
    graph = model.graph
    initializers = {initializer.name: initializer for initializer in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    output_layer, lens = producers["logits"], producers[LENS_OUTPUT_NAME]

    table_source = producers[output_layer.input[1]].input[0]
    if producers[output_layer.input[1]].op_type != "Transpose":
        sys.exit("the output layer doesn't multiply by the transposed word table")
    if table_source in producers and producers[table_source].op_type == "Cast":
        table_source = producers[table_source].input[0]
    table_name = f"{table_source.removesuffix('.float16')}.transposed"
    lens_attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in lens.attribute}
    if lens.op_type != "Gemm" or len(lens.input) != 2 or lens_attributes.get("transB") != 1:
        sys.exit("the lens isn't a Gemm with the transposed word table")

    rounder = Rounder(arguments.bits)
    new_nodes = []
    rounded = 0
    for node in graph.node:
        if node.name == output_layer.name or node.name == lens.name:
            if table_name not in rounder.made:
                table = np.ascontiguousarray(numpy_helper.to_array(initializers[table_source]).astype(np.float32).T)
            else:
                table = None
            new_nodes += rounder.multiply(graph, node.input[0], table, table_name, node.output[0], node.name)
            del table
            continue
        source = constant_weight(node, initializers, producers)
        if source is None:
            new_nodes.append(node)
            continue
        name = source.removesuffix(".float16")
        has_bias = node.op_type == "Gemm" and len(node.input) > 2 and node.input[2] != ""
        product = f"{node.output[0]}/product" if has_bias else node.output[0]
        new_nodes += rounder.multiply(graph, node.input[0], float32_weight(node, source, initializers), name, product, node.name)
        if has_bias:
            new_nodes.append(helper.make_node("Add", [product, node.input[2]], [node.output[0]], name=f"{node.name}/bias"))
        rounded += 1
    del graph.node[:]
    graph.node.extend(new_nodes)
    prune(model)
    print(f"rounded the layers' {rounded} weights and the word table for the output layer and the lens")

    output_path = rounded_path(arguments.model, arguments.bits)
    onnx.save(model, str(output_path))
    with output_path.open("rb") as model_file:
        sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    print(f"wrote {output_path.name}: {output_path.stat().st_size:,} bytes, SHA-256 {sha256}")


def rounded_matrices(path):
    """Yields each distinct rounded weight in a file this script made, as float32 [N, K] (N outputs, K summed), with the
    scale of every number's group, [N, K / GROUP_SIZE]: (weight name, weights, scales)."""
    model = onnx.load(str(path))
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    seen = set()
    for node in model.graph.node:
        if node.op_type == "MatMulNBits" and node.input[1] not in seen:
            seen.add(node.input[1])
            attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}
            columns, rows, bits = attributes["N"], attributes["K"], attributes["bits"]
            packed = numpy_helper.to_array(initializers[node.input[1]])
            if bits == 4:
                steps = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(columns, -1)
            else:
                steps = packed.reshape(columns, -1)
            scales = numpy_helper.to_array(initializers[node.input[2]]).reshape(columns, -1)
            weights = (steps[:, :rows].astype(np.float32) - 2 ** (bits - 1)) * np.repeat(scales, GROUP_SIZE, axis=1)[:, :rows]
            yield node.input[1], weights, scales
        elif node.op_type == "MatMul" and f"{node.input[1]}.integers" in initializers and node.input[1] not in seen:
            seen.add(node.input[1])
            integers = numpy_helper.to_array(initializers[f"{node.input[1]}.integers"]).astype(np.float32)
            scales = numpy_helper.to_array(initializers[f"{node.input[1]}.scales"])
            groups, group, columns = integers.shape
            weights = np.ascontiguousarray((integers * scales).reshape(groups * group, columns).T)
            yield node.input[1], weights, np.ascontiguousarray(scales.reshape(groups, columns).T)


if __name__ == "__main__":
    main()
