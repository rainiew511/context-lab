"""Write the reference files the page's tests compare against: tokenizer offsets, greedy generation and next tokens.

tools/fixtures/tokenizer.json: for the test strings in DESIGN.md section 5, each model's token IDs,
Python's offsets, and the offsets computed from token bytes the way the page computes them (code points).
tools/fixtures/greedy.json: greedy generation in PyTorch float32, one token at a time (section 7). Each
step has the chosen token, the two highest probabilities, and the continuation decoded so far, with
the bytes of a character that isn't complete yet.
tools/fixtures/next_token.json: for the 16 prompts tools/check.py uses, the token IDs, PyTorch float32's
50 most probable next tokens and the entropy of the whole next-token distribution (section 16).
tools/fixtures/attention.json: for the check prompt, PyTorch float32's attention row at the final position for
every head, and one head's full matrix (section 9), rounded to 8 decimal places.
tools/fixtures/switched_off.json: for three prompts with heads or whole layers switched off, PyTorch float32's
20 most probable next tokens and the entropy, with the parts switched off computed the way tools/check.py
computes them without switches (section 16).
tools/fixtures/lens.json: for three prompt tokens with every switch on and one with heads switched off, each row of
PyTorch's logit lens as its 10 most probable next tokens, computed in float64: in float32, PyTorch's own rounding put
one row 2.5e-5 from the float64 value, more than the browser's (section 16).
tools/fixtures/next_token_rounded.json: with --rounded and a rounded file's name, such as gpt2-4bit, the same as
next_token.json for PyTorch running that file's rounded weights, read back from models/ the way tools/check.py --bits
does; each run adds or replaces that one file's entry and writes nothing else (section 14).

Usage:
    uv run tools/make_fixtures.py
    uv run tools/make_fixtures.py --rounded gpt2-4bit
"""

import argparse
import codecs
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from check import CHECK_PROMPT, CHECKS, PROMPTS, computed_another_way, next_token_probabilities, row_probabilities, use_rounded_weights
from export import MODELS, lens_logits
from quantize import rounded_matrices, rounded_path

FIXTURES_DIRECTORY = Path(__file__).resolve().parent / "fixtures"
NEXT_TOKEN_COUNT = 50
SWITCHED_OFF_TOKEN_COUNT = 20
SWITCHED_OFF_PROMPTS = [CHECK_PROMPT, "The capital of France is", "Once upon a time, there was a"]
LENS_TOKEN_COUNT = 10
# Prompts and which of their tokens the lens fixture reads.
LENS_CASES = [(CHECK_PROMPT, "last"), (CHECK_PROMPT, "middle"), ("The capital of France is", "last")]
ATTENTION_DECIMALS = 8
TEST_STRINGS = [
    CHECK_PROMPT,
    "埃菲尔铁塔在巴黎。\n\n它建于1889年。",
    "Family: \N{MAN}\N{ZERO WIDTH JOINER}\N{WOMAN}\N{ZERO WIDTH JOINER}\N{GIRL}\N{ZERO WIDTH JOINER}\N{BOY}"
    " and flag \N{REGIONAL INDICATOR SYMBOL LETTER F}\N{REGIONAL INDICATOR SYMBOL LETTER R} ok \N{GRINNING FACE}",
    "Same line.\n\nSame line.\n\nSame line.",
    "  \n\nLead and tail.\n\n  ",
    "A card. Another card",
    "Cafe\N{COMBINING ACUTE ACCENT} au lait",
    "Line one\r\nLine two\t\tend",
    "Text with <|endoftext|> inside",
    "Numbers 1234567 and   multiple   spaces",
    "\N{ZERO WIDTH NO-BREAK SPACE}using System; // a\N{ZERO WIDTH NO-BREAK SPACE}b",
    "\N{ZERO WIDTH NO-BREAK SPACE}'s and it\N{ZERO WIDTH NO-BREAK SPACE}'s, x \N{ZERO WIDTH NO-BREAK SPACE}= y",
    "a \x85b, x\x85's, x \x85= and \x85\x85 end",
]
GREEDY_PROMPTS = [
    CHECK_PROMPT,
    "埃菲尔铁塔在巴黎。\n\n它建于",
    "Party emojis: \N{PARTY POPPER}",
    "(Reporting by Steve Holland; Editing by",
    "</html>",
]
GREEDY_STEPS = 12


def byte_table():
    """Maps each character of a byte-level token to the byte it stands for (the table GPT-2 and Qwen share)."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [byte for byte in range(256) if byte not in visible]
    table = {chr(byte): byte for byte in visible}
    table |= {chr(256 + index): byte for index, byte in enumerate(hidden)}
    return table


BYTE_TABLE = byte_table()


def token_bytes(tokenizer, token_ids):
    """Each token's bytes: byte-level tokens through the byte table, added tokens as their own text."""
    added = {token.content for token in tokenizer.added_tokens_decoder.values()}
    return [
        piece.encode("utf-8") if piece in added else bytes(BYTE_TABLE[character] for character in piece)
        for piece in tokenizer.convert_ids_to_tokens(token_ids)
    ]


def byte_offsets(pieces, text):
    """Each token's code-point offsets, from its bytes; None when the bytes don't rebuild the text."""
    if b"".join(pieces) != text.encode("utf-8"):
        return None
    code_point_of_byte = [index for index, character in enumerate(text) for _ in character.encode("utf-8")]
    offsets, start = [], 0
    for piece in pieces:
        end = start + len(piece)
        offsets.append([code_point_of_byte[start], code_point_of_byte[end - 1] + 1])
        start = end
    return offsets


def tokenizer_fixture(tokenizer):
    normalizer = tokenizer.backend_tokenizer.normalizer
    strings = []
    for text in TEST_STRINGS:
        encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        model_text = normalizer.normalize_str(text) if normalizer else text
        strings.append(
            {
                "text": text,
                "ids": encoding["input_ids"],
                "python_offsets": [list(pair) for pair in encoding["offset_mapping"]],
                "normalizer_changes_text": model_text != text,
                "byte_offsets": byte_offsets(token_bytes(tokenizer, encoding["input_ids"]), model_text),
            }
        )
    return {"normalizer": type(normalizer).__name__ if normalizer else None, "strings": strings}


def decode_continuation(tokenizer, token_ids, end_of_text_id):
    """The continuation's complete characters, and the bytes of an unfinished last character in hex."""
    data = b"".join(token_bytes(tokenizer, [token_id for token_id in token_ids if token_id != end_of_text_id]))
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = decoder.decode(data, final=False)
    return text, decoder.getstate()[0].hex(" ").upper()


def greedy_fixture(model, tokenizer, start_token_ids):
    end_of_text_id = model.config.eos_token_id
    prompts = []
    for prompt in GREEDY_PROMPTS:
        input_ids = start_token_ids + tokenizer(prompt, add_special_tokens=False)["input_ids"]
        continuation, steps = [], []
        while len(steps) < GREEDY_STEPS and end_of_text_id not in continuation:
            with torch.no_grad():
                logits = model(torch.tensor([input_ids + continuation]), use_cache=False).logits
            probabilities = next_token_probabilities(logits.numpy())
            top_id, runner_up_id = np.argsort(-probabilities)[:2].tolist()
            continuation.append(top_id)
            text, pending_bytes = decode_continuation(tokenizer, continuation, end_of_text_id)
            steps.append(
                {
                    "id": top_id,
                    "probability": float(probabilities[top_id]),
                    "runner_up_id": runner_up_id,
                    "runner_up_probability": float(probabilities[runner_up_id]),
                    "is_end_of_text": top_id == end_of_text_id,
                    "text": text,
                    "pending_bytes": pending_bytes,
                }
            )
        prompts.append({"prompt": prompt, "input_ids": input_ids, "steps": steps})
    return {"end_of_text_id": end_of_text_id, "prompts": prompts}


def next_token_fixture(model, tokenizer, start_token_ids):
    """For each check prompt: the token IDs, the most probable next tokens and the distribution's entropy in bits."""
    prompts = []
    for prompt in PROMPTS:
        input_ids = start_token_ids + tokenizer(prompt, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = model(torch.tensor([input_ids]), use_cache=False).logits
        probabilities = next_token_probabilities(logits.numpy())
        top_ids = np.argsort(-probabilities, kind="stable")[:NEXT_TOKEN_COUNT].tolist()
        positive = probabilities[probabilities > 0]
        prompts.append(
            {
                "prompt": prompt,
                "input_ids": input_ids,
                "top": [{"id": token_id, "probability": float(probabilities[token_id])} for token_id in top_ids],
                "entropy_bits": float(-(positive * np.log2(positive)).sum()),
            }
        )
    return prompts


def attention_fixture(model, tokenizer, start_token_ids):
    """The check prompt's attention: each head's row at the final position, and the full matrix of one middle-layer head."""
    input_ids = start_token_ids + tokenizer(CHECK_PROMPT, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        attentions = model(torch.tensor([input_ids]), use_cache=False, output_attentions=True).attentions
    rounded = lambda values: [round(float(value), ATTENTION_DECIMALS) for value in values]
    layer, head = len(attentions) // 2, 0
    return {
        "prompt": CHECK_PROMPT,
        "input_ids": input_ids,
        "final_rows": [[rounded(layer_attention[0, head_index, -1]) for head_index in range(layer_attention.shape[1])] for layer_attention in attentions],
        "matrix": {"layer": layer, "head": head, "values": [rounded(row) for row in attentions[layer][0, head]]},
    }


def switched_off_fixture(model, tokenizer, start_token_ids, parts, cases):
    """For each case and prompt: the parts switched off as the page sends them, the token IDs, and PyTorch's most
    probable next tokens and entropy in bits with those parts computed another way."""
    entries = []
    for switched_off in cases:
        for prompt in SWITCHED_OFF_PROMPTS:
            input_ids = start_token_ids + tokenizer(prompt, add_special_tokens=False)["input_ids"]
            with computed_another_way(model, parts, switched_off), torch.no_grad():
                logits = model(torch.tensor([input_ids]), use_cache=False).logits
            probabilities = next_token_probabilities(logits.numpy())
            top_ids = np.argsort(-probabilities, kind="stable")[:SWITCHED_OFF_TOKEN_COUNT].tolist()
            positive = probabilities[probabilities > 0]
            entries.append(
                {
                    "prompt": prompt,
                    "input_ids": input_ids,
                    "switched_off": {
                        "heads": [{"layer": layer, "head": head} for layer, head in switched_off.get("heads", [])],
                        "layers": switched_off.get("layers", []),
                    },
                    "top": [{"id": token_id, "probability": float(probabilities[token_id])} for token_id in top_ids],
                    "entropy_bits": float(-(positive * np.log2(positive)).sum()),
                }
            )
    return entries


def lens_fixture(model, tokenizer, start_token_ids, parts, heads_off):
    """For each case: the token IDs, the token read, the parts switched off as the page sends them, and each row of
    PyTorch's logit lens there as its most probable next tokens; the last case has the given heads off."""
    entries = []
    for prompt, where, switched_off in [(prompt, where, {}) for prompt, where in LENS_CASES] + [(CHECK_PROMPT, "last", heads_off)]:
        input_ids = start_token_ids + tokenizer(prompt, add_special_tokens=False)["input_ids"]
        position = len(input_ids) - 1 if where == "last" else len(input_ids) // 2
        with computed_another_way(model, parts, switched_off), torch.no_grad():
            hidden_states = model(torch.tensor([input_ids]), use_cache=False, output_hidden_states=True).hidden_states
            rows = row_probabilities(lens_logits(model, parts["final_norm"], hidden_states, torch.tensor([position])).numpy())
        entries.append(
            {
                "prompt": prompt,
                "input_ids": input_ids,
                "position": position,
                "switched_off": {"heads": [{"layer": layer, "head": head} for layer, head in switched_off.get("heads", [])], "layers": []},
                "rows": [
                    [{"id": int(token_id), "probability": float(row[token_id])} for token_id in np.argsort(-row, kind="stable")[:LENS_TOKEN_COUNT]]
                    for row in rows
                ],
            }
        )
    return entries


def write_json(path, data):
    """Indented JSON with each list of numbers on one line, so a regenerated fixture shows a readable diff."""
    text = json.dumps(data, indent=2, ensure_ascii=False)
    text = re.sub(r"\[\s+([-0-9.e,\s]+?)\s+\]", lambda match: "[" + re.sub(r"\s+", " ", match.group(1)) + "]", text)
    path.write_text(text + "\n")


def rounded_fixture(model_key, bits):
    """next_token.json's entry for PyTorch running a rounded file's weights in place of the ones they were rounded from."""
    source = MODELS[model_key]
    path = rounded_path(model_key, bits)
    if not path.exists():
        sys.exit(f"{path.name} is missing; run tools/quantize.py {model_key} {bits} first.")
    model = AutoModelForCausalLM.from_pretrained(
        source["hugging_face_id"], revision=source["revision"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(source["hugging_face_id"], revision=source["revision"])
    replaced, largest_steps = use_rounded_weights(model, rounded_matrices(path))
    print(f"PyTorch runs {path.name}'s {replaced} rounded weights, each within {largest_steps:.3f} steps of its original")
    with path.open("rb") as model_file:
        sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    origin = {"hugging_face_id": source["hugging_face_id"], "revision": source["revision"], "file": path.name, "file_sha256": sha256}
    return origin | {"prompts": next_token_fixture(model, tokenizer, CHECKS[model_key]["start_token_ids"])}


def main():
    parser = argparse.ArgumentParser(description="Write the reference files the page's tests compare against.")
    rounded_names = [f"{model_key}-{bits}bit" for model_key in MODELS for bits in (8, 4)]
    parser.add_argument("--rounded", choices=rounded_names, help="add one rounded file's next-token references, and write nothing else")
    rounded = parser.parse_args().rounded
    if rounded is not None:
        model_key, width = rounded.rsplit("-", 1)
        path = FIXTURES_DIRECTORY / "next_token_rounded.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        data[rounded] = rounded_fixture(model_key, int(width.removesuffix("bit")))
        for entry in data[rounded]["prompts"]:
            print(f"{rounded:16} top next-token probability {entry['top'][0]['probability']:.3f}, entropy {entry['entropy_bits']:.2f} bits: {entry['prompt'][:30]!r}")
        write_json(path, dict(sorted(data.items())))
        print(f"wrote {path.name} with {', '.join(sorted(data))}")
        return
    tokenizer_data, greedy_data, next_token_data, attention_data, switched_off_data, lens_data, problems = {}, {}, {}, {}, {}, {}, []
    for model_key, source in MODELS.items():
        model = AutoModelForCausalLM.from_pretrained(
            source["hugging_face_id"], revision=source["revision"], dtype=torch.float32, attn_implementation="eager"
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(source["hugging_face_id"], revision=source["revision"])
        with open(hf_hub_download(source["hugging_face_id"], "tokenizer.json", revision=source["revision"]), "rb") as tokenizer_file:
            tokenizer_sha256 = hashlib.file_digest(tokenizer_file, "sha256").hexdigest()
        origin = {"hugging_face_id": source["hugging_face_id"], "revision": source["revision"]}

        tokenizer_data[model_key] = origin | {"tokenizer_json_sha256": tokenizer_sha256} | tokenizer_fixture(tokenizer)
        for entry in tokenizer_data[model_key]["strings"]:
            if entry["byte_offsets"] == entry["python_offsets"]:
                status = "offsets from bytes match Python's"
            elif entry["normalizer_changes_text"]:
                status = "offsets from bytes differ: the normalizer changes this text"
            else:
                status = "OFFSETS FROM BYTES DISAGREE WITH PYTHON'S"
                problems.append(f"{model_key}: offsets from bytes disagree with Python's on {entry['text']!r}")
            print(f"{model_key:10} {len(entry['ids']):3d} tokens, {status}: {entry['text'][:30]!r}")

        greedy_data[model_key] = origin | greedy_fixture(model, tokenizer, CHECKS[model_key]["start_token_ids"])
        for entry in greedy_data[model_key]["prompts"]:
            steps = entry["steps"]
            smallest_gap = min(step["probability"] - step["runner_up_probability"] for step in steps)
            pending_steps = sum(bool(step["pending_bytes"]) for step in steps)
            print(
                f"{model_key:10} {len(steps):3d} greedy steps, end of text: {'yes' if steps[-1]['is_end_of_text'] else 'no '}, "
                f"steps with pending bytes {pending_steps:2d}, smallest top-2 gap {smallest_gap:.1e}: "
                f"{entry['prompt'][:24]!r} -> {steps[-1]['text'][:30]!r}"
            )

        next_token_data[model_key] = origin | {"prompts": next_token_fixture(model, tokenizer, CHECKS[model_key]["start_token_ids"])}
        attention_data[model_key] = origin | attention_fixture(model, tokenizer, CHECKS[model_key]["start_token_ids"])
        final_rows = attention_data[model_key]["final_rows"]
        print(f"{model_key:10} attention: {len(final_rows)} layers x {len(final_rows[0])} heads, rows of {len(final_rows[0][0])} tokens")
        for entry in next_token_data[model_key]["prompts"]:
            print(
                f"{model_key:10} {len(entry['input_ids']):3d} tokens, top next-token probability "
                f"{entry['top'][0]['probability']:.3f}, entropy {entry['entropy_bits']:.2f} bits: {entry['prompt'][:30]!r}"
            )

        settings = CHECKS[model_key]
        cases = [case for case in settings["switched_off_cases"] if set(case) <= {"heads", "layers"}]
        cases.append(settings["self_test_switched_off"])
        switched_off_data[model_key] = origin | {
            "cases": switched_off_fixture(model, tokenizer, settings["start_token_ids"], source["parts"], cases)
        }
        for entry in switched_off_data[model_key]["cases"]:
            print(
                f"{model_key:10} {len(entry['switched_off']['heads'])} heads and {len(entry['switched_off']['layers'])} layers off, "
                f"top next-token probability {entry['top'][0]['probability']:.3f}: {entry['prompt'][:30]!r}"
            )

        heads_off = next(case for case in settings["switched_off_cases"] if set(case) == {"heads"} and len(case["heads"]) > 1)
        model.to(torch.float64)
        lens_data[model_key] = origin | {"cases": lens_fixture(model, tokenizer, settings["start_token_ids"], source["parts"], heads_off)}
        for entry in lens_data[model_key]["cases"]:
            print(
                f"{model_key:10} lens at token {entry['position']} with {len(entry['switched_off']['heads'])} heads off: "
                f"{len(entry['rows'])} rows, the last one's top probability {entry['rows'][-1][0]['probability']:.3f}: {entry['prompt'][:30]!r}"
            )

    if problems:
        sys.exit("\n".join(problems))
    FIXTURES_DIRECTORY.mkdir(exist_ok=True)
    write_json(FIXTURES_DIRECTORY / "tokenizer.json", tokenizer_data)
    write_json(FIXTURES_DIRECTORY / "greedy.json", greedy_data)
    write_json(FIXTURES_DIRECTORY / "next_token.json", next_token_data)
    write_json(FIXTURES_DIRECTORY / "attention.json", attention_data)
    write_json(FIXTURES_DIRECTORY / "switched_off.json", switched_off_data)
    write_json(FIXTURES_DIRECTORY / "lens.json", lens_data)
    print(f"wrote {FIXTURES_DIRECTORY.name}/tokenizer.json, greedy.json, next_token.json, attention.json, switched_off.json and lens.json")


if __name__ == "__main__":
    main()
