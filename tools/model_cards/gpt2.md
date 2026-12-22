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

- Inputs: `input_ids`, shape [1, T], with T from 2 to 1,024; and the switches, in float32, 1 for on and 0 for off: `head_switches` [12, 12], `attention_switches` [12] and `feed_forward_switches` [12].
- Outputs: `logits`; `attn.0` to `attn.11`, each [1, 12, T, T]; `hidden.0` to `hidden.12`, the embeddings and then each layer's output.

## Switching parts off

A head's switch multiplies that head's output before its layer's output projection, so 0 switches the head off (zero ablation). A layer's attention and feed-forward switches multiply what those two parts add to the residual stream, so a layer with both at 0 passes its input on unchanged. With every switch at 1, the file gives exactly the outputs of the previous version, which had no switches (commit `1d66787`): on ONNX Runtime CPU, every output was identical on four inputs.

## Changes from the original

The weights are the original float32 values, converted to ONNX. The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states, and the switches are multiplications added to the graph. Nothing was retrained.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 497,902,299 bytes, SHA-256 `e66581dc5e3a86c1f0b6acd62f723a448a4bf0f608b8c1b7b6131bb036fa2856` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | OpenAI's license for GPT-2 |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/1ba87e7/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/1ba87e7/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, with every switch on, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 2.0e-5 in attention weights and 6.9e-6 in next-token probabilities. With parts switched off, compared with PyTorch computing the same thing another way (a head's slice of the output projection set to zero, a part's output projection set to zero, or the layer taken out of the model), they were 2.0e-5 and 4.3e-6. The top 10 next tokens matched every time.

## License

MIT, as OpenAI published it (their modified MIT license is in `LICENSE`). OpenAI asks that you use GPT-2 responsibly and clearly indicate content created with it.
