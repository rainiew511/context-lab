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

- Inputs: `input_ids`, shape [1, T], with T from 2 to 1,024; and the switches, in float32, 1 for on and 0 for off: `head_switches` [28, 16], `attention_switches` [28] and `feed_forward_switches` [28]; and `lens_position`, int64 [1], the token the logit lens is read at.
- Outputs: `logits`; `attn.0` to `attn.27`, each [1, 16, T, T]; `hidden.0` to `hidden.28`, the embeddings and then each layer's output; and `lens_logits` [29, 151,936], the logit lens at `lens_position`.

## Switching parts off

A head's switch multiplies that head's output before its layer's output projection, so 0 switches the head off (zero ablation). A layer's attention and feed-forward switches multiply what those two parts add to the residual stream, so a layer with both at 0 passes its input on unchanged. With every switch at 1, the file's logits, attention and hidden states are exactly those of the first version, which had no switches (commit `aa2ddc2`): on ONNX Runtime CPU, every one of those outputs was identical on 64, 128 and 256 random tokens.

## The logit lens

`lens_logits` shows what the model would guess if it stopped after each layer: the hidden state at `lens_position` after the embeddings (row 0) and after each layer (row r is after layer r − 1, up to row 28, after layer 27), each put through the final norm and the unembedding. The last hidden state is already normed, so the last row is the model's own logits at that token. It is a readout of intermediate states: the middle layers were never trained to give answers.

## Rounded versions

`model-8bit.onnx` and `model-4bit.onnx` are the same model with its weights rounded to 8 and 4 bits, for Context Lab's bits switch, which shows how rounding the weights changes the answers. Every weight that multiplies, in each layer, the output layer and the logit lens, is rounded with ONNX Runtime's weight quantizer: symmetrically, in groups of 32 numbers that share one scale, to 256 or 16 levels. The token lookup keeps its float16 table, and the output layer and the lens share one rounded copy of the word table, so the lens's last row stays equal to the logits. Nothing was retrained. The inputs and outputs are the same as `model.onnx`'s.

The 4-bit file uses ONNX Runtime's `MatMulNBits` operator. The 8-bit file stores 8-bit integers, each turned back into float32 by a `Cast`, a `Mul` by its group's scale and a `Reshape` in front of a plain `MatMul`, which ONNX Runtime Web runs faster on WebGPU. Load both with the same session config as `model.onnx`, which also keeps the 8-bit file's weights from being turned into float32 copies while loading.

In Context Lab's Fake news example, the original and the 8-bit file answer "Nvidia" for the real plan and "Apple" with the fake news, while the 4-bit file still answers "Nvidia" for the real plan (76.8%) but "a" with the fake news (13.9%, with "Apple" second at 11.4%).

## Changes from the original

The weights were cast from the original bfloat16 to float16, which halves the file, and converted to ONNX. Inside the graph each weight passes through a Cast to float32, so every calculation runs in float32: with float16 arithmetic, ONNX Runtime Web 1.31.1 on WebGPU gave next-token probabilities up to 0.045 away from PyTorch float32 (Apple M5 Pro, 2 December). The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states, the switches are multiplications added to the graph, and the logit lens reuses the final norm and the unembedding. Nothing was retrained.

To load the file in ONNX Runtime Web, set the session config entry `optimization.disable_specified_optimizers` to `ConstantFolding;FuseFp16InitializerToFp32NodeTransformer`. Otherwise those two optimizers replace the casts with float32 copies of the weights while loading, which needs more than the 4 GiB of WebAssembly memory.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 1,192,524,798 bytes, SHA-256 `d240948519a25ec44fad804644a71bd542ba5fd1e8edd1e046e32ab8b5f6201a` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `model-8bit.onnx` | the 8-bit version: 982,270,686 bytes, SHA-256 `d96b27f1414e8e5d13d372378d3ea2fab1723bfaa0c9e93853ae541cef5d1a24` |
| `check-8bit.json` | its comparison with PyTorch, and its values for Context Lab's load-time self-test |
| `model-4bit.onnx` | the 4-bit version: 684,220,899 bytes, SHA-256 `994b779da0bcc429017ac6a74003553472564c492680d263bf4582792b78dcd0` |
| `check-4bit.json` | the same for the 4-bit version |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | the original Apache 2.0 license |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/6feb608/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/6feb608/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, with every switch on, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 1.3e-5 in attention weights and 9.2e-6 in next-token probabilities. With parts switched off, compared with PyTorch computing the same thing another way (a head's slice of the output projection set to zero, a part's output projection set to zero, or the layer taken out of the model), they were 1.3e-5 and 1.5e-5. The top 10 next tokens matched every time. The logit lens, read at the first, a middle and the last token of 64 and 256 random tokens and of a check prompt, with every switch on and with four heads off, was within 1.9e-5 of PyTorch computing it the same way, with the same top 10 next tokens in every row apart from tokens whose probabilities differ by less than 1e-5, and its last row equal to the logits.

The rounded files were made with [`tools/quantize.py`](https://github.com/rainiew511/context-lab/blob/fa253d1/tools/quantize.py) and checked with `tools/check.py --bits`, against PyTorch running the same rounded weights, read back from each file: next-token probabilities were within 3.2e-6 (8 bits) and 5.3e-6 (4 bits), attention weights within 1.4e-5 and 2.1e-5, and the logit lens within 1.3e-5 and 1.0e-5, with the same top 10 next tokens every time.

## License

Apache 2.0, like the original; see `LICENSE`.
