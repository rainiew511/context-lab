"""Export a Context Lab model to one ONNX file in models/.

The file runs one forward pass over the whole sequence, with no cache, and calculates in float32.
Input: input_ids, shape [1, T], with T from 2 to 1,024.
Outputs: logits, attn.0 to attn.{L-1} (each [1, heads, T, T]) and hidden.0 to hidden.{L}.

Qwen's file stores its weights in float16, each followed by a Cast to float32, which halves the file.
ONNX Runtime's ConstantFolding and FuseFp16InitializerToFp32NodeTransformer optimizers would turn those
casts back into float32 weights while loading, so the page turns both off for this file.

Usage:
    uv run tools/export.py gpt2
    uv run tools/export.py qwen3-base
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from transformers import AutoModelForCausalLM

MODELS = {
    "gpt2": {
        "hugging_face_id": "openai-community/gpt2",
        "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "store_weights_as_float16": False,
    },
    "qwen3-base": {
        "hugging_face_id": "Qwen/Qwen3-0.6B-Base",
        "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "store_weights_as_float16": True,
    },
}
MODELS_DIRECTORY = Path(__file__).resolve().parent.parent / "models"


class AllOutputs(torch.nn.Module):
    """Returns the logits, every layer's attention weights and every hidden state from one forward pass."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        output = self.model(input_ids=input_ids, use_cache=False, output_attentions=True, output_hidden_states=True)
        return (output.logits, *output.attentions, *output.hidden_states)


def store_weights_as_float16(model_proto):
    """Stores each float32 weight in float16 with a Cast to float32 in front of it; returns how many it stored.

    Scalars and the rotary frequencies stay float32, as in the original model.
    """
    graph = model_proto.graph
    casts = []
    for initializer in graph.initializer:
        name = initializer.name
        if initializer.data_type != TensorProto.FLOAT or not initializer.dims or name.endswith("rotary_emb.inv_freq"):
            continue
        stored_name = f"{name}.float16"
        float16_values = numpy_helper.to_array(initializer).astype(np.float16)
        initializer.CopyFrom(numpy_helper.from_array(float16_values, stored_name))
        casts.append(helper.make_node("Cast", [stored_name], [name], name=f"cast_to_float32.{name}", to=TensorProto.FLOAT))
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    return len(casts)


def main():
    parser = argparse.ArgumentParser(description="Export a Context Lab model to ONNX.")
    parser.add_argument("model", choices=MODELS)
    model_key = parser.parse_args().model
    source = MODELS[model_key]

    # Eager attention returns the attention weights; SDPA would return none.
    model = AutoModelForCausalLM.from_pretrained(
        source["hugging_face_id"],
        revision=source["revision"],
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    layer_count = model.config.num_hidden_layers
    output_names = (
        ["logits"]
        + [f"attn.{layer}" for layer in range(layer_count)]
        + [f"hidden.{layer}" for layer in range(layer_count + 1)]
    )

    MODELS_DIRECTORY.mkdir(exist_ok=True)
    output_path = MODELS_DIRECTORY / f"{model_key}.onnx"
    sequence_length = torch.export.Dim("sequence_length", min=2, max=1024)
    example_input_ids = torch.randint(100, 5000, (1, 16), generator=torch.Generator().manual_seed(0))

    start = time.perf_counter()
    onnx_program = torch.onnx.export(
        AllOutputs(model),
        (example_input_ids,),
        input_names=["input_ids"],
        output_names=output_names,
        dynamic_shapes={"input_ids": {1: sequence_length}},
        dynamo=True,
        optimize=True,
    )
    # Node metadata holds the exporter's stack traces, which include local file paths.
    for node in onnx_program.model.graph:
        node.metadata_props.clear()
    stored_count = 0
    if source["store_weights_as_float16"]:
        model_proto = onnx_program.model_proto
        stored_count = store_weights_as_float16(model_proto)
        onnx.save(model_proto, output_path)
    else:
        onnx_program.save(output_path, external_data=False)
    seconds = time.perf_counter() - start

    model_bytes = output_path.read_bytes()
    user_name = Path.home().name
    if user_name.encode() in model_bytes:
        output_path.unlink()
        raise SystemExit(f"Deleted {output_path.name}: it contained the user name {user_name!r}.")
    sha256 = hashlib.sha256(model_bytes).hexdigest()
    stored = f", {stored_count} weights stored in float16" if stored_count else ""
    print(f"{output_path.name}: {len(model_bytes):,} bytes, SHA-256 {sha256}, exported in {seconds:.0f} s{stored}")


if __name__ == "__main__":
    main()
