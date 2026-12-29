"""Check an exported Context Lab model against PyTorch and record the values for its load-time self-test.

Runs models/<model>.onnx on ONNX Runtime CPU and the original model in PyTorch float32 with eager
attention, on 64 and 256 random tokens and on a set of prompts, with every switch on. Then it switches
parts off and compares the file with PyTorch computing the same thing another way: a head off against
the model with that head's slice of the layer's attention output projection set to zero, a layer's
attention or feed-forward part off against that part's output projection set to zero, and a whole layer
off against the model with that layer taken out. It compares the logit lens with PyTorch computing it the
same way, at the first, a middle and the last token. Fails if a difference exceeds the tolerances in
DESIGN.md section 16. Writes models/<model>.check.json with the results and the check prompt's top 5
next tokens, with every switch on and with one head and one layer off, and in one middle row of its lens,
which the page's self-test compares against (section 10).

With --bits 8 or 4, it checks models/<model>-<bits>bit.onnx, made by tools/quantize.py, the same way, against PyTorch
running that file's rounded weights: each one, read back from the file, replaces the weight it was rounded from, and the
output layer gets the rounded copy of the word table while the token lookup keeps the original. It writes
models/<model>-<bits>bit.check.json.

Usage:
    uv run tools/check.py gpt2
    uv run tools/check.py qwen3-base
    uv run tools/check.py gpt2 --bits 4
"""

import argparse
import contextlib
import hashlib
import json
import sys

import numpy as np
import onnxruntime
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D

from export import LENS_INPUT_NAME, LENS_OUTPUT_NAME, MODELS, MODELS_DIRECTORY, SWITCH_INPUT_NAMES, lens_logits
from quantize import GROUP_SIZE, rounded_matrices, rounded_path

CHECKS = {
    "gpt2": {
        "start_token_ids": [50256],
        "attention_tolerance": 1e-4,
        "probability_tolerance": 2e-5,
        "same_top_10_required": True,
        # Parts switched off: heads as [layer, head], a layer's attention or feed-forward part, whole layers.
        "switched_off_cases": [
            {"heads": [[10, 7]]},
            {"heads": [[0, 1], [5, 3], [10, 7], [11, 11]]},
            {"attention": [4]},
            {"feed_forward": [4]},
            {"layers": [0]},
            {"layers": [5]},
            {"layers": [11]},
        ],
        "self_test_switched_off": {"heads": [[6, 6]], "layers": [1]},
    },
    "qwen3-base": {
        "start_token_ids": [],
        "attention_tolerance": 1e-4,
        "probability_tolerance": 2e-5,
        "same_top_10_required": True,
        "switched_off_cases": [
            {"heads": [[11, 10]]},
            {"heads": [[0, 1], [9, 3], [11, 10], [27, 15]]},
            {"attention": [14]},
            {"feed_forward": [14]},
            {"layers": [0]},
            {"layers": [14]},
            {"layers": [27]},
        ],
        "self_test_switched_off": {"heads": [[1, 10]], "layers": [14]},
    },
}
RANDOM_SEQUENCE_LENGTHS = (64, 256)
CHECK_PROMPT = "The Eiffel Tower is in Rome.\n\nThe Eiffel Tower is in the city of"
PROMPTS = [
    CHECK_PROMPT,
    "埃菲尔铁塔在巴黎。\n\n它建于1889年。",
    "Family: \N{MAN}\N{ZERO WIDTH JOINER}\N{WOMAN}\N{ZERO WIDTH JOINER}\N{GIRL}\N{ZERO WIDTH JOINER}\N{BOY}"
    " and flag \N{REGIONAL INDICATOR SYMBOL LETTER F}\N{REGIONAL INDICATOR SYMBOL LETTER R} ok \N{GRINNING FACE}",
    "Same line.\n\nSame line.\n\nSame line.",
    "  \n\nLead and tail.\n\n  ",
    "A card. Another card",
    "Café au lait",
    "Line one\r\nLine two\t\tend",
    "Numbers 1234567 and   multiple   spaces",
    "The capital of France is",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):\n    ",
    "Once upon a time, there was a",
    "The opposite of hot is",
    "Water boils at a temperature of",
    "Context Lab is a public web app for testing how context changes what a transformer predicts. You type or paste "
    "context, edit it as paragraph cards, keep the question separate, run a real model in your own browser, and inspect "
    "the result. Two prompts, A and B, can be compared. The model that answers is",
]
LAST_HIDDEN_STATE_TOLERANCE = 1e-4
# Each kind of switch in the self-test's switched-off case must move one of the check prompt's top 5 probabilities by
# at least this much, so a browser that ignored it would miss the self-test by far more than the tolerance.
SELF_TEST_SWITCH_EFFECT = 1e-3
# The self-test compares the top 5 in order, so neighbouring probabilities in the top 6 must be at least this far apart;
# the browser's next-token probabilities are within 2e-5 of PyTorch's (section 16).
SELF_TEST_RANK_GAP = 1e-4
# Two tokens whose probabilities are closer than this may swap places in a top 10 (DESIGN.md section 16, near ties).
NEAR_TIE_MARGIN = 1e-5
# The lens's last row and the file's logits come from the same calculation, so they must agree to float32 rounding.
LENS_LAST_ROW_TOLERANCE = 1e-7


def next_token_probabilities(logits):
    """Softmax in float64 over the logits at the final position."""
    final_logits = np.asarray(logits, dtype=np.float64)[0, -1]
    exponentials = np.exp(final_logits - final_logits.max())
    return exponentials / exponentials.sum()


def largest_difference(onnx_arrays, reference_tensors):
    return max(float(np.abs(array - tensor.numpy()).max()) for array, tensor in zip(onnx_arrays, reference_tensors))


def expected_shapes(config, length):
    """Output names in file order, with their shapes for a sequence of the given length."""
    layer_count = config.num_hidden_layers
    shapes = {"logits": (1, length, config.vocab_size)}
    shapes |= {f"attn.{layer}": (1, config.num_attention_heads, length, length) for layer in range(layer_count)}
    shapes |= {f"hidden.{layer}": (1, length, config.hidden_size) for layer in range(layer_count + 1)}
    shapes[LENS_OUTPUT_NAME] = (layer_count + 1, config.vocab_size)
    return shapes


def describe(switched_off):
    """The parts switched off, in words: "layer 0 head 0, layer 11 off"."""
    parts = [f"layer {layer} head {head}" for layer, head in switched_off.get("heads", [])]
    parts += [f"layer {layer}'s attention" for layer in switched_off.get("attention", [])]
    parts += [f"layer {layer}'s feed-forward" for layer in switched_off.get("feed_forward", [])]
    parts += [f"layer {layer}" for layer in switched_off.get("layers", [])]
    return ", ".join(parts) + " off"


def switch_inputs(config, switched_off):
    """The file's switch inputs: every switch on, except those of the parts switched off."""
    layer_count, head_count = config.num_hidden_layers, config.num_attention_heads
    heads = np.ones((layer_count, head_count), dtype=np.float32)
    attention = np.ones(layer_count, dtype=np.float32)
    feed_forward = np.ones(layer_count, dtype=np.float32)
    for layer, head in switched_off.get("heads", []):
        heads[layer, head] = 0
    for layer in switched_off.get("attention", []) + switched_off.get("layers", []):
        attention[layer] = 0
    for layer in switched_off.get("feed_forward", []) + switched_off.get("layers", []):
        feed_forward[layer] = 0
    return dict(zip(SWITCH_INPUT_NAMES, (heads, attention, feed_forward)))


def run_file(session, config, input_ids, switched_off, lens_position=None):
    """Every output of the file, by name, for the token IDs with the given parts switched off and the lens at the given
    token, the last one when none is given."""
    output_names = [output.name for output in session.get_outputs()]
    position = len(input_ids) - 1 if lens_position is None else lens_position
    feeds = {"input_ids": np.array([input_ids], dtype=np.int64), LENS_INPUT_NAME: np.array([position], dtype=np.int64)}
    return dict(zip(output_names, session.run(None, feeds | switch_inputs(config, switched_off))))


def row_probabilities(logits):
    """Softmax in float64 of each row."""
    values = np.asarray(logits, dtype=np.float64)
    exponentials = np.exp(values - values.max(axis=-1, keepdims=True))
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def zero_inputs(projection, start, end):
    """Sets the projection's weights for its inputs start to end to zero, so those inputs add nothing."""
    if isinstance(projection, Conv1D):
        projection.weight[start:end, :] = 0
    else:
        projection.weight[:, start:end] = 0


@contextlib.contextmanager
def computed_another_way(model, parts, switched_off):
    """Changes the PyTorch model to compute the switched-off parts without switches, and restores it afterwards.

    A head off: its slice of the layer's attention output projection set to zero. A layer's attention or
    feed-forward part off: that part's output projection, weights and bias, set to zero. A whole layer off:
    the layer taken out of the model.
    """
    container_path, _, attribute = parts["layers"].rpartition(".")
    container = model.get_submodule(container_path)
    layers = getattr(container, attribute)
    removed = set(switched_off.get("layers", []))
    if removed and len(set(getattr(model.config, "layer_types", None) or [None])) > 1:
        raise SystemExit("taking a layer out of the model needs every layer to have the same attention type")
    head_count = model.config.num_attention_heads
    saved = []
    try:
        with torch.no_grad():
            for layer, head in switched_off.get("heads", []):
                projection = layers[layer].get_submodule(parts["attention_output_projection"])
                saved.append((projection.weight, projection.weight.clone()))
                input_count = projection.weight.shape[0] if isinstance(projection, Conv1D) else projection.in_features
                head_size = input_count // head_count
                zero_inputs(projection, head * head_size, (head + 1) * head_size)
            for path, part_layers in (
                (parts["attention_output_projection"], switched_off.get("attention", [])),
                (parts["feed_forward_output_projection"], switched_off.get("feed_forward", [])),
            ):
                for layer in part_layers:
                    projection = layers[layer].get_submodule(path)
                    for parameter in (projection.weight, projection.bias):
                        if parameter is not None:
                            saved.append((parameter, parameter.clone()))
                            parameter.zero_()
        if removed:
            setattr(container, attribute, torch.nn.ModuleList(block for index, block in enumerate(layers) if index not in removed))
        yield model
    finally:
        setattr(container, attribute, layers)
        with torch.no_grad():
            for parameter, original in reversed(saved):
                parameter.copy_(original)


def compare(session, model, input_ids):
    """Runs ONNX Runtime and PyTorch on the same token IDs; returns the largest differences and any wrong shapes."""
    onnx_outputs = run_file(session, model.config, input_ids, {})
    with torch.no_grad():
        reference = model(torch.tensor([input_ids]), use_cache=False, output_attentions=True, output_hidden_states=True)

    wrong_shapes = [
        f"{name} has shape {onnx_outputs[name].shape}, expected {shape}"
        for name, shape in expected_shapes(model.config, len(input_ids)).items()
        if onnx_outputs[name].shape != shape
    ]
    layer_count = model.config.num_hidden_layers
    onnx_probabilities = next_token_probabilities(onnx_outputs["logits"])
    reference_probabilities = next_token_probabilities(reference.logits.numpy())
    differences = {
        "tokens": len(input_ids),
        "attention": largest_difference([onnx_outputs[f"attn.{layer}"] for layer in range(layer_count)], reference.attentions),
        "next_token_probabilities": float(np.abs(onnx_probabilities - reference_probabilities).max()),
        "hidden_states": largest_difference(
            [onnx_outputs[f"hidden.{layer}"] for layer in range(layer_count + 1)], reference.hidden_states
        ),
        "same_top_10": np.argsort(-onnx_probabilities)[:10].tolist() == np.argsort(-reference_probabilities)[:10].tolist(),
    }
    return differences, wrong_shapes


def compare_switched_off(session, model, parts, input_ids, switched_off):
    """Runs the file with parts switched off and PyTorch computing them another way; returns the largest differences.

    With a whole layer taken out, PyTorch returns a layer fewer, so only the next-token probabilities are compared.
    """
    onnx_outputs = run_file(session, model.config, input_ids, switched_off)
    with computed_another_way(model, parts, switched_off), torch.no_grad():
        reference = model(torch.tensor([input_ids]), use_cache=False, output_attentions=True, output_hidden_states=True)
    onnx_probabilities = next_token_probabilities(onnx_outputs["logits"])
    reference_probabilities = next_token_probabilities(reference.logits.numpy())
    differences = {
        "tokens": len(input_ids),
        "next_token_probabilities": float(np.abs(onnx_probabilities - reference_probabilities).max()),
        "same_top_10": np.argsort(-onnx_probabilities)[:10].tolist() == np.argsort(-reference_probabilities)[:10].tolist(),
    }
    if not switched_off.get("layers"):
        layer_count = model.config.num_hidden_layers
        differences["attention"] = largest_difference(
            [onnx_outputs[f"attn.{layer}"] for layer in range(layer_count)], reference.attentions
        )
        differences["hidden_states"] = largest_difference(
            [onnx_outputs[f"hidden.{layer}"] for layer in range(layer_count + 1)], reference.hidden_states
        )
    return differences


def last_hidden_state_difference(model, input_ids):
    """How far unembedding the last hidden state is from the logits; near zero means that state is already normed."""
    with torch.no_grad():
        reference = model(torch.tensor([input_ids]), use_cache=False, output_hidden_states=True)
        unembedded = model.get_output_embeddings()(reference.hidden_states[-1])
    return float((unembedded - reference.logits).abs().max())


def pytorch_probabilities(model, input_ids):
    with torch.no_grad():
        return next_token_probabilities(model(torch.tensor([input_ids]), use_cache=False).logits.numpy())


def top_next_tokens(model, tokenizer, input_ids, count):
    """The most probable next tokens in PyTorch float32, with their probabilities."""
    probabilities = pytorch_probabilities(model, input_ids)
    top_ids = np.argsort(-probabilities)[:count].tolist()
    return [
        {"id": token_id, "piece": tokenizer.decode([token_id]), "probability": float(probabilities[token_id])}
        for token_id in top_ids
    ]


def compare_lens(session, model, parts, input_ids, position, switched_off):
    """The file's lens at the token against PyTorch computing it the same way, with heads or parts of layers switched
    off; and the lens's last row against the file's own logits at that token."""
    onnx_outputs = run_file(session, model.config, input_ids, switched_off, position)
    with computed_another_way(model, parts, switched_off), torch.no_grad():
        reference = model(torch.tensor([input_ids]), use_cache=False, output_hidden_states=True)
        reference_lens = lens_logits(model, parts["final_norm"], reference.hidden_states, torch.tensor([position])).numpy()
    onnx_probabilities = row_probabilities(onnx_outputs[LENS_OUTPUT_NAME])
    reference_probabilities = row_probabilities(reference_lens)
    own = row_probabilities(onnx_outputs["logits"][0, position])
    return {
        "tokens": len(input_ids),
        "position": position,
        "lens_probabilities": float(np.abs(onnx_probabilities - reference_probabilities).max()),
        "same_top_10": all(
            np.argsort(-onnx_row)[:10].tolist() == np.argsort(-reference_row)[:10].tolist()
            for onnx_row, reference_row in zip(onnx_probabilities, reference_probabilities)
        ),
        "same_top_10_apart_from_near_ties": all(
            all(
                abs(reference_row[onnx_id] - reference_row[reference_id]) <= NEAR_TIE_MARGIN
                for onnx_id, reference_id in zip(np.argsort(-onnx_row)[:10], np.argsort(-reference_row)[:10])
            )
            for onnx_row, reference_row in zip(onnx_probabilities, reference_probabilities)
        ),
        "last_row_against_logits": float(np.abs(onnx_probabilities[-1] - own).max()),
    }


def lens_top_next_tokens(model, parts, tokenizer, input_ids, row, count):
    """The most probable next tokens in one row of PyTorch's lens at the last token, with their probabilities."""
    with torch.no_grad():
        hidden_states = model(torch.tensor([input_ids]), use_cache=False, output_hidden_states=True).hidden_states
        probabilities = row_probabilities(lens_logits(model, parts["final_norm"], hidden_states, torch.tensor([len(input_ids) - 1])).numpy())[row]
    return [
        {"id": token_id, "piece": tokenizer.decode([token_id]), "probability": float(probabilities[token_id])}
        for token_id in np.argsort(-probabilities)[:count].tolist()
    ]


def switch_effects(model, parts, input_ids, switched_off, top_ids):
    """How far each kind of switch in the case moves the top tokens' probabilities: the case against the case
    without its heads, and against the case without its layers."""
    with computed_another_way(model, parts, switched_off):
        whole = pytorch_probabilities(model, input_ids)[top_ids]
    effects = {}
    for kind in ("heads", "layers"):
        without_kind = {key: value for key, value in switched_off.items() if key != kind}
        with computed_another_way(model, parts, without_kind):
            effects[kind] = float(np.abs(whole - pytorch_probabilities(model, input_ids)[top_ids]).max())
    return effects


def use_rounded_weights(model, matrices):
    """Put each rounded weight into the model in place of the weight it was rounded from, which is found by value: every
    rounded number lies within one step of its group's scale from the original. Returns how many weights were replaced
    and the largest distance from an original, in steps."""
    candidates = []
    for name, module in model.named_modules():
        if isinstance(module, Conv1D):
            candidates.append((name, module, module.weight.detach().numpy().T))
        elif isinstance(module, torch.nn.Linear):
            candidates.append((name, module, module.weight.detach().numpy()))
    sample = np.random.default_rng(0)
    replaced, largest = 0, 0.0
    for weight_name, weights, scales in matrices:
        same_shape = [entry for entry in candidates if entry[2].shape == weights.shape]
        if not same_shape:
            sys.exit(f"{weight_name}: no weight of the model has its shape {weights.shape}")
        rows, columns = sample.integers(0, weights.shape[0], 256), sample.integers(0, weights.shape[1], 256)
        name, module, original = min(same_shape, key=lambda entry: np.abs(entry[2][rows, columns] - weights[rows, columns]).max())
        # ONNX Runtime stores a group's scale as negative when the group's largest number is positive, so a step is its size.
        steps = np.abs(np.repeat(scales, GROUP_SIZE, axis=1)[:, : weights.shape[1]])
        distance = np.abs(original - weights)
        # Qwen's file was made from its float16 weights, which differ from PyTorch's by up to 3e-8.
        if np.any(distance > steps * (1 + 1e-3) + 1e-7):
            sys.exit(f"{weight_name}: the closest weight of the model, {name}, isn't within one step of it everywhere")
        largest = max(largest, float(np.divide(distance, steps, out=np.zeros_like(distance), where=steps > 0).max()))
        rounded = weights.T if isinstance(module, Conv1D) else weights
        module.weight = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(rounded)), requires_grad=False)
        candidates = [entry for entry in candidates if entry[0] != name]
        replaced += 1
    return replaced, largest


def main():
    parser = argparse.ArgumentParser(description="Check an exported Context Lab model against PyTorch.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--bits", type=int, choices=(8, 4), help="check the file with its weights rounded to this many bits")
    arguments = parser.parse_args()
    model_key, bits = arguments.model, arguments.bits
    source, settings = MODELS[model_key], CHECKS[model_key]
    model_path = rounded_path(model_key, bits) if bits else MODELS_DIRECTORY / f"{model_key}.onnx"
    if not model_path.exists():
        tool = f"tools/quantize.py {model_key} {bits}" if bits else f"tools/export.py {model_key}"
        sys.exit(f"{model_path.name} is missing; run {tool} first.")

    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    model = AutoModelForCausalLM.from_pretrained(
        source["hugging_face_id"], revision=source["revision"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(source["hugging_face_id"], revision=source["revision"])
    if bits:
        replaced, largest_steps = use_rounded_weights(model, rounded_matrices(model_path))
        print(f"PyTorch runs the file's {replaced} rounded weights, each within {largest_steps:.3f} steps of its original")

    input_names = [model_input.name for model_input in session.get_inputs()]
    if input_names != ["input_ids", *SWITCH_INPUT_NAMES, LENS_INPUT_NAME]:
        sys.exit(f"{model_path.name} does not take input_ids, the switches and the lens position: {input_names}")
    output_names = [output.name for output in session.get_outputs()]
    if output_names != list(expected_shapes(model.config, 2)):
        sys.exit(f"{model_path.name} does not have logits, one attention output per layer and every hidden state: {output_names}")

    def prompt_token_ids(prompt):
        return settings["start_token_ids"] + tokenizer(prompt, add_special_tokens=False)["input_ids"]

    cases = [
        (f"{length} random tokens", np.random.default_rng(1).integers(100, 5000, size=length).tolist())
        for length in RANDOM_SEQUENCE_LENGTHS
    ]
    cases += [(repr(prompt[:30]), prompt_token_ids(prompt)) for prompt in PROMPTS]

    failures, results = [], []
    for label, input_ids in cases:
        differences, wrong_shapes = compare(session, model, input_ids)
        results.append({"input": label} | differences)
        failures += [f"{label}: {problem}" for problem in wrong_shapes]
        if differences["attention"] > settings["attention_tolerance"]:
            failures.append(f"{label}: attention differs by {differences['attention']:.1e}")
        if differences["next_token_probabilities"] > settings["probability_tolerance"]:
            failures.append(f"{label}: next-token probabilities differ by {differences['next_token_probabilities']:.1e}")
        if settings["same_top_10_required"] and not differences["same_top_10"]:
            failures.append(f"{label}: the top 10 next tokens differ from PyTorch")
        print(
            f"{label:34} {differences['tokens']:3d} tokens: attention {differences['attention']:.1e}, "
            f"next-token probabilities {differences['next_token_probabilities']:.1e}, "
            f"hidden states {differences['hidden_states']:.1e}, same top 10: {'yes' if differences['same_top_10'] else 'no'}"
        )
    print(f"limits: attention {settings['attention_tolerance']:.0e}, next-token probabilities {settings['probability_tolerance']:.0e}")

    check_prompt_ids = prompt_token_ids(CHECK_PROMPT)
    self_test_case = settings["self_test_switched_off"]
    switched_off_inputs = [("256 random tokens", cases[1][1]), ("check prompt", check_prompt_ids)]
    switched_off_results = []
    print("parts switched off, against PyTorch computed another way:")
    for switched_off in [*settings["switched_off_cases"], self_test_case]:
        for label, input_ids in switched_off_inputs:
            differences = compare_switched_off(session, model, source["parts"], input_ids, switched_off)
            switched_off_results.append({"input": label, "switched_off": describe(switched_off)} | differences)
            name = f"{describe(switched_off)}, {label}"
            if differences.get("attention", 0) > settings["attention_tolerance"]:
                failures.append(f"{name}: attention differs by {differences['attention']:.1e}")
            if differences["next_token_probabilities"] > settings["probability_tolerance"]:
                failures.append(f"{name}: next-token probabilities differ by {differences['next_token_probabilities']:.1e}")
            if settings["same_top_10_required"] and not differences["same_top_10"]:
                failures.append(f"{name}: the top 10 next tokens differ from PyTorch")
            attention = f"attention {differences['attention']:.1e}, " if "attention" in differences else ""
            print(
                f"  {name:52} {attention}next-token probabilities {differences['next_token_probabilities']:.1e}, "
                f"same top 10: {'yes' if differences['same_top_10'] else 'no'}"
            )

    lens_results = []
    print("logit lens, against PyTorch computed the same way:")
    lens_inputs = [("64 random tokens", cases[0][1]), ("256 random tokens", cases[1][1]), ("check prompt", check_prompt_ids)]
    heads_off = next(case for case in settings["switched_off_cases"] if set(case) == {"heads"} and len(case["heads"]) > 1)
    for label, input_ids in lens_inputs:
        for position in (0, len(input_ids) // 2, len(input_ids) - 1):
            for switched_off in ({}, heads_off) if label == "check prompt" else ({},):
                differences = compare_lens(session, model, source["parts"], input_ids, position, switched_off)
                lens_results.append({"input": label, "switched_off": describe(switched_off) if switched_off else ""} | differences)
                name = f"{label}, token {position}" + (f", {describe(switched_off)}" if switched_off else "")
                if differences["lens_probabilities"] > settings["probability_tolerance"]:
                    failures.append(f"{name}: the lens's probabilities differ by {differences['lens_probabilities']:.1e}")
                if not differences["same_top_10_apart_from_near_ties"]:
                    failures.append(f"{name}: a row of the lens has another top 10 than PyTorch's, beyond near ties")
                if differences["last_row_against_logits"] > LENS_LAST_ROW_TOLERANCE:
                    failures.append(f"{name}: the lens's last row is {differences['last_row_against_logits']:.1e} from the logits")
                print(
                    f"  {name:72} lens probabilities {differences['lens_probabilities']:.1e}, same top 10 in every row: "
                    f"{'yes' if differences['same_top_10'] else 'no'}, apart from near ties: {'yes' if differences['same_top_10_apart_from_near_ties'] else 'no'}, "
                    f"last row against the logits {differences['last_row_against_logits']:.1e}"
                )

    normed_difference = last_hidden_state_difference(model, check_prompt_ids)
    if normed_difference > LAST_HIDDEN_STATE_TOLERANCE:
        failures.append(f"unembedding the last hidden state misses the logits by {normed_difference:.1e}; it is not normed")
    print(f"last hidden state: unembedding it gives the logits within {normed_difference:.1e}")
    top_6 = top_next_tokens(model, tokenizer, check_prompt_ids, 6)
    with computed_another_way(model, source["parts"], self_test_case):
        switched_off_top_6 = top_next_tokens(model, tokenizer, check_prompt_ids, 6)
    top_5, switched_off_top_5 = top_6[:5], switched_off_top_6[:5]
    for name, top in (("check prompt", top_6), (f"check prompt with {describe(self_test_case)}", switched_off_top_6)):
        smallest_gap = min(first["probability"] - second["probability"] for first, second in zip(top, top[1:]))
        print(f"{name}, top 5: " + ", ".join(f"{entry['piece']!r} {entry['probability']:.4f}" for entry in top[:5]))
        print(f"  neighbouring probabilities in its top 6 are at least {smallest_gap:.1e} apart")
        if smallest_gap < SELF_TEST_RANK_GAP:
            failures.append(f"{name}: two of its top 6 probabilities are only {smallest_gap:.1e} apart, so the browser could order them differently")
    lens_row, lens_top_6 = None, []
    for offset in (0, 1, -1, 2, -2, 3, -3):
        row = (model.config.num_hidden_layers + 1) // 2 + offset
        top = lens_top_next_tokens(model, source["parts"], tokenizer, check_prompt_ids, row, 6)
        smallest_gap = min(first["probability"] - second["probability"] for first, second in zip(top, top[1:]))
        if smallest_gap >= SELF_TEST_RANK_GAP:
            lens_row, lens_top_6 = row, top
            break
    if lens_row is None:
        failures.append("no middle row of the check prompt's lens has its top 6 probabilities far enough apart for the self-test")
    else:
        print(f"check prompt's lens, row {lens_row}, top 5: " + ", ".join(f"{entry['piece']!r} {entry['probability']:.4f}" for entry in lens_top_6[:5]))
    effects = switch_effects(model, source["parts"], check_prompt_ids, self_test_case, [entry["id"] for entry in switched_off_top_5])
    for kind, effect in effects.items():
        print(f"  the {kind} switched off move its top 5 probabilities by up to {effect:.1e}")
        if effect < SELF_TEST_SWITCH_EFFECT:
            failures.append(f"the self-test's {kind} switched off move its top 5 probabilities by only {effect:.1e}")

    with model_path.open("rb") as model_file:
        sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    report = {
        "model": model_key,
        **({"bits": bits} if bits else {}),
        "file": model_path.name,
        "file_bytes": model_path.stat().st_size,
        "file_sha256": sha256,
        "source": {"hugging_face_id": source["hugging_face_id"], "revision": source["revision"]},
        "versions": {"onnxruntime": onnxruntime.__version__, "torch": torch.__version__, "transformers": transformers.__version__},
        "tolerances": {"attention": settings["attention_tolerance"], "next_token_probabilities": settings["probability_tolerance"]},
        "results": results,
        "switched_off_results": switched_off_results,
        "lens_results": lens_results,
        "last_hidden_state_unembedding_difference": normed_difference,
        "self_test": {
            "prompt": CHECK_PROMPT,
            "input_ids": check_prompt_ids,
            "top_5": top_5,
            "switched_off": {
                "heads": [{"layer": layer, "head": head} for layer, head in self_test_case["heads"]],
                "layers": self_test_case["layers"],
                "top_5": switched_off_top_5,
            },
            # Row 0 of the lens is the embeddings, and row r is after layer r - 1.
            "lens": {"row": lens_row, "top_5": lens_top_6[:5]},
        },
        "failures": failures,
    }
    report_path = MODELS_DIRECTORY / f"{model_path.stem}.check.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {report_path.name}")
    if failures:
        sys.exit("FAILED\n" + "\n".join(failures))
    print("passed")


if __name__ == "__main__":
    main()
