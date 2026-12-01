---
license: mit
base_model: openai-community/gpt2
tags:
- onnx
- attention
- interpretability
---

# GPT-2 small for Context Lab

An ONNX export of [GPT-2 small](https://huggingface.co/openai-community/gpt2) (commit `607a30d`) made for [Context Lab](https://github.com/rainiew511/context-lab), a web app that runs the model in your browser and shows how context changes its predictions and attention.

## What the file computes

One forward pass over the whole sequence, with no cache, in float32.

- Input: `input_ids`, shape [1, T], with T from 2 to 1,024.
- Outputs: `logits`; `attn.0` to `attn.11`, each [1, 12, T, T]; `hidden.0` to `hidden.12`, the embeddings and then each layer's output.

## Changes from the original

The weights are the original float32 values, converted to ONNX. The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states. Nothing was retrained.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 497,891,156 bytes, SHA-256 `81a27e864d7ae906ec2cbb5ff595bb427e6b35cfd0613e6e4d08d04ef4f080be` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | OpenAI's license for GPT-2 |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/2e35491/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/2e35491/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 2.0e-5 in attention weights and 6.9e-6 in next-token probabilities, and the top 10 next tokens matched every time.

## License

MIT, as OpenAI published it (their modified MIT license is in `LICENSE`). OpenAI asks that you use GPT-2 responsibly and clearly indicate content created with it.
