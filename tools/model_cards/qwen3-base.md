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

One forward pass over the whole sequence, with no cache. The weights are stored in float16; every calculation runs in float32.

- Inputs: `input_ids`, shape [1, T], with T from 2 to 1,024; and the switches, in float32, 1 for on and 0 for off: `head_switches` [28, 16], `attention_switches` [28] and `feed_forward_switches` [28].
- Outputs: `logits`; `attn.0` to `attn.27`, each [1, 16, T, T]; `hidden.0` to `hidden.28`, the embeddings and then each layer's output.

## Switching parts off

A head's switch multiplies that head's output before its layer's output projection, so 0 switches the head off (zero ablation). A layer's attention and feed-forward switches multiply what those two parts add to the residual stream, so a layer with both at 0 passes its input on unchanged. With every switch at 1, the file gives exactly the outputs of the previous version, which had no switches (commit `aa2ddc2`): on ONNX Runtime CPU, every output was identical on four inputs.

## Changes from the original

The weights were cast from the original bfloat16 to float16, which halves the file, and converted to ONNX. Inside the graph each weight passes through a Cast to float32, so every calculation runs in float32: with float16 arithmetic, ONNX Runtime Web 1.31.1 on WebGPU gave next-token probabilities up to 0.045 away from PyTorch float32 (Apple M5 Pro, 2 December). The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states, and the switches are multiplications added to the graph. Nothing was retrained.

To load the file in ONNX Runtime Web, set the session config entry `optimization.disable_specified_optimizers` to `ConstantFolding;FuseFp16InitializerToFp32NodeTransformer`. Otherwise those two optimizers replace the casts with float32 copies of the weights while loading, which needs more than the 4 GiB of WebAssembly memory.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 1,192,515,952 bytes, SHA-256 `9d3097d9c797af1f61081f657eece1e47e1a5ee2be79e5618b7822629d350971` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | the original Apache 2.0 license |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/1ba87e7/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/1ba87e7/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, with every switch on, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 1.3e-5 in attention weights and 9.2e-6 in next-token probabilities. With parts switched off, compared with PyTorch computing the same thing another way (a head's slice of the output projection set to zero, a part's output projection set to zero, or the layer taken out of the model), they were 1.3e-5 and 1.5e-5. The top 10 next tokens matched every time.

## License

Apache 2.0, like the original; see `LICENSE`.
