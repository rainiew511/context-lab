---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
tags:
- onnx
- attention
- interpretability
---

# Qwen3-0.6B-Base for Context Lab

An ONNX export of [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (commit `da87bfb`) made for [Context Lab](https://github.com/rainiew511/context-lab), a web app that runs the model in your browser and shows how context changes its predictions and attention.

## What the file computes

One forward pass over the whole sequence, with no cache, in float16.

- Input: `input_ids`, shape [1, T], with T from 2 to 1,024.
- Outputs: `logits`; `attn.0` to `attn.27`, each [1, 16, T, T]; `hidden.0` to `hidden.28`, the embeddings and then each layer's output.

## Changes from the original

The weights were cast from the original bfloat16 to float16, which WebGPU supports, and converted to ONNX. The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states. Nothing was retrained.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 1,192,480,940 bytes, SHA-256 `f00f0b6a50290b03c5d7ec62f881046798bc2860699e5197bef17d27c4dbec32` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | the original Apache 2.0 license |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/2e35491/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/2e35491/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 6.3e-3 in attention weights and 1.8e-3 in next-token probabilities. The top 10 next tokens matched on 15 of 18 inputs; float16 can swap candidates whose probabilities are close.

## License

Apache 2.0, like the original; see `LICENSE`.
