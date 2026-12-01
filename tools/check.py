"""Check an exported Context Lab model against PyTorch and record the values for its load-time self-test.

Runs models/<model>.onnx on ONNX Runtime CPU and the original model in PyTorch float32 with eager
attention, on 64 and 256 random tokens and on a set of prompts. Fails if a difference exceeds the
tolerances in DESIGN.md section 16. Writes models/<model>.check.json with the results and the check
prompt's top 5 next tokens, which the page's self-test compares against (section 10).

Usage:
    uv run tools/check.py gpt2
    uv run tools/check.py qwen3-base
"""

import argparse
import hashlib
import json
import sys

import numpy as np
import onnxruntime
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from export import MODELS, MODELS_DIRECTORY

CHECKS = {
    "gpt2": {
        "start_token_ids": [50256],
        "attention_tolerance": 1e-4,
        "probability_tolerance": 2e-5,
        "same_top_10_required": True,
    },
    "qwen3-base": {
        "start_token_ids": [],
        "attention_tolerance": 0.01,
        "probability_tolerance": 5e-3,
        "same_top_10_required": False,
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
    return shapes


def compare(session, model, input_ids):
    """Runs ONNX Runtime and PyTorch on the same token IDs; returns the largest differences and any wrong shapes."""
    output_names = [output.name for output in session.get_outputs()]
    onnx_outputs = dict(zip(output_names, session.run(None, {"input_ids": np.array([input_ids], dtype=np.int64)})))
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


def last_hidden_state_difference(model, input_ids):
    """How far unembedding the last hidden state is from the logits; near zero means that state is already normed."""
    with torch.no_grad():
        reference = model(torch.tensor([input_ids]), use_cache=False, output_hidden_states=True)
        unembedded = model.get_output_embeddings()(reference.hidden_states[-1])
    return float((unembedded - reference.logits).abs().max())


def top_next_tokens(model, tokenizer, input_ids, count):
    """The most probable next tokens in PyTorch float32, with their probabilities."""
    with torch.no_grad():
        logits = model(torch.tensor([input_ids]), use_cache=False).logits
    probabilities = next_token_probabilities(logits.numpy())
    top_ids = np.argsort(-probabilities)[:count].tolist()
    return [
        {"id": token_id, "piece": tokenizer.decode([token_id]), "probability": float(probabilities[token_id])}
        for token_id in top_ids
    ]


def main():
    parser = argparse.ArgumentParser(description="Check an exported Context Lab model against PyTorch.")
    parser.add_argument("model", choices=MODELS)
    model_key = parser.parse_args().model
    source, settings = MODELS[model_key], CHECKS[model_key]
    model_path = MODELS_DIRECTORY / f"{model_key}.onnx"
    if not model_path.exists():
        sys.exit(f"{model_path.name} is missing; run tools/export.py {model_key} first.")

    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    model = AutoModelForCausalLM.from_pretrained(
        source["hugging_face_id"], revision=source["revision"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(source["hugging_face_id"], revision=source["revision"])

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
    normed_difference = last_hidden_state_difference(model, check_prompt_ids)
    if normed_difference > LAST_HIDDEN_STATE_TOLERANCE:
        failures.append(f"unembedding the last hidden state misses the logits by {normed_difference:.1e}; it is not normed")
    print(f"last hidden state: unembedding it gives the logits within {normed_difference:.1e}")
    top_5 = top_next_tokens(model, tokenizer, check_prompt_ids, 5)
    print("check prompt, top 5: " + ", ".join(f"{entry['piece']!r} {entry['probability']:.4f}" for entry in top_5))

    with model_path.open("rb") as model_file:
        sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    report = {
        "model": model_key,
        "file": model_path.name,
        "file_bytes": model_path.stat().st_size,
        "file_sha256": sha256,
        "source": {"hugging_face_id": source["hugging_face_id"], "revision": source["revision"]},
        "versions": {"onnxruntime": onnxruntime.__version__, "torch": torch.__version__, "transformers": transformers.__version__},
        "tolerances": {"attention": settings["attention_tolerance"], "next_token_probabilities": settings["probability_tolerance"]},
        "results": results,
        "last_hidden_state_unembedding_difference": normed_difference,
        "self_test": {"prompt": CHECK_PROMPT, "input_ids": check_prompt_ids, "top_5": top_5},
        "failures": failures,
    }
    report_path = MODELS_DIRECTORY / f"{model_key}.check.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {report_path.name}")
    if failures:
        sys.exit("FAILED\n" + "\n".join(failures))
    print("passed")


if __name__ == "__main__":
    main()
