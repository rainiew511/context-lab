"""Export a Context Lab model to one ONNX file in models/.

The file runs one forward pass over the whole sequence, with no cache, and calculates in float32.
Inputs: input_ids, shape [1, T], with T from 2 to 1,024, and the switches, float32, 1 for on and 0 for off:
head_switches [L, heads], attention_switches [L] and feed_forward_switches [L]. A head's switch multiplies its
output before its layer's output projection; a layer's attention and feed-forward switches multiply what those
parts add to the residual stream, so a layer with both at 0 passes its input on unchanged.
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
from functools import partial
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
        # Where each layer's parts are: the list of layers in the model, then paths inside one layer.
        "parts": {
            "layers": "transformer.h",
            "attention": "attn",
            "attention_output_projection": "attn.c_proj",
            "feed_forward": "mlp",
            "feed_forward_output_projection": "mlp.c_proj",
        },
    },
    "qwen3-base": {
        "hugging_face_id": "Qwen/Qwen3-0.6B-Base",
        "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "store_weights_as_float16": True,
        "parts": {
            "layers": "model.layers",
            "attention": "self_attn",
            "attention_output_projection": "self_attn.o_proj",
            "feed_forward": "mlp",
            "feed_forward_output_projection": "mlp.down_proj",
        },
    },
}
MODELS_DIRECTORY = Path(__file__).resolve().parent.parent / "models"
SWITCH_INPUT_NAMES = ["head_switches", "attention_switches", "feed_forward_switches"]


class Switches:
    """The switches of the forward pass that is running; outside one they are None, and the hooks change nothing."""

    def __init__(self):
        self.heads = None
        self.attention = None
        self.feed_forward = None


def switch_heads(switches, layer, head_count, module, args):
    """Multiplies each head's output by its switch, before the layer's output projection."""
    if switches.heads is None:
        return None
    (joined_heads,) = args
    by_head = joined_heads.unflatten(-1, (head_count, -1)) * switches.heads[layer].unsqueeze(-1)
    return (by_head.flatten(-2),)


def switch_attention(switches, layer, module, args, output):
    """Multiplies what the layer's attention part adds by its switch; the attention weights pass unchanged."""
    if switches.attention is None:
        return None
    attention_output, *rest = output
    return (attention_output * switches.attention[layer], *rest)


def switch_feed_forward(switches, layer, module, args, output):
    """Multiplies what the layer's feed-forward part adds by its switch."""
    if switches.feed_forward is None:
        return None
    return output * switches.feed_forward[layer]


class AllOutputs(torch.nn.Module):
    """Returns the logits, every layer's attention weights and every hidden state from one forward pass, with the switches applied."""

    def __init__(self, model, parts):
        super().__init__()
        self.model = model
        self.switches = Switches()
        head_count = model.config.num_attention_heads
        for layer, block in enumerate(model.get_submodule(parts["layers"])):
            block.get_submodule(parts["attention_output_projection"]).register_forward_pre_hook(
                partial(switch_heads, self.switches, layer, head_count)
            )
            block.get_submodule(parts["attention"]).register_forward_hook(partial(switch_attention, self.switches, layer))
            block.get_submodule(parts["feed_forward"]).register_forward_hook(partial(switch_feed_forward, self.switches, layer))

    def forward(self, input_ids, head_switches, attention_switches, feed_forward_switches):
        self.switches.heads = head_switches
        self.switches.attention = attention_switches
        self.switches.feed_forward = feed_forward_switches
        try:
            output = self.model(input_ids=input_ids, use_cache=False, output_attentions=True, output_hidden_states=True)
        finally:
            self.switches.heads = self.switches.attention = self.switches.feed_forward = None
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
    head_count = model.config.num_attention_heads
    output_names = (
        ["logits"]
        + [f"attn.{layer}" for layer in range(layer_count)]
        + [f"hidden.{layer}" for layer in range(layer_count + 1)]
    )

    MODELS_DIRECTORY.mkdir(exist_ok=True)
    output_path = MODELS_DIRECTORY / f"{model_key}.onnx"
    sequence_length = torch.export.Dim("sequence_length", min=2, max=1024)
    example_input_ids = torch.randint(100, 5000, (1, 16), generator=torch.Generator().manual_seed(0))
    every_switch_on = (torch.ones(layer_count, head_count), torch.ones(layer_count), torch.ones(layer_count))

    start = time.perf_counter()
    onnx_program = torch.onnx.export(
        AllOutputs(model, source["parts"]).eval(),
        (example_input_ids, *every_switch_on),
        input_names=["input_ids", *SWITCH_INPUT_NAMES],
        output_names=output_names,
        dynamic_shapes={"input_ids": {1: sequence_length}} | {name: None for name in SWITCH_INPUT_NAMES},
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
