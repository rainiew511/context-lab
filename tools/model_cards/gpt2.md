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

- Inputs: `input_ids`, shape [1, T], with T from 2 to 1,024; and the switches, in float32, 1 for on and 0 for off: `head_switches` [12, 12], `attention_switches` [12] and `feed_forward_switches` [12]; and `lens_position`, int64 [1], the token the logit lens is read at.
- Outputs: `logits`; `attn.0` to `attn.11`, each [1, 12, T, T]; `hidden.0` to `hidden.12`, the embeddings and then each layer's output; and `lens_logits` [13, 50,257], the logit lens at `lens_position`.

## Switching parts off

A head's switch multiplies that head's output before its layer's output projection, so 0 switches the head off (zero ablation). A layer's attention and feed-forward switches multiply what those two parts add to the residual stream, so a layer with both at 0 passes its input on unchanged. With every switch at 1, the file's logits, attention and hidden states are exactly those of the first version, which had no switches (commit `1d66787`): on ONNX Runtime CPU, every one of those outputs was identical on 64, 128 and 256 random tokens.

## The logit lens

`lens_logits` shows what the model would guess if it stopped after each layer: the hidden state at `lens_position` after the embeddings (row 0) and after each layer (row r is after layer r − 1, up to row 12, after layer 11), each put through the final norm and the unembedding. The last hidden state is already normed, so the last row is the model's own logits at that token. It is a readout of intermediate states: the middle layers were never trained to give answers.

## Changes from the original

The weights are the original float32 values, converted to ONNX. The model was loaded with eager attention so the graph can return every layer's attention weights and hidden states, the switches are multiplications added to the graph, and the logit lens reuses the final norm and the unembedding. Nothing was retrained.

## Files

| File | Contents |
|---|---|
| `model.onnx` | the model: 497,906,822 bytes, SHA-256 `4a50afa68757f8107f12b5e73240d99467a2749963da1380cb7454b3810ed86a` |
| `check.json` | the comparison with PyTorch, and the values for Context Lab's load-time self-test |
| `tokenizer.json`, `tokenizer_config.json` | the original tokenizer files, unchanged |
| `LICENSE` | OpenAI's license for GPT-2 |

## How it was made and checked

Made with [`tools/export.py`](https://github.com/rainiew511/context-lab/blob/6feb608/tools/export.py) and checked with [`tools/check.py`](https://github.com/rainiew511/context-lab/blob/6feb608/tools/check.py), using PyTorch 2.15.0, transformers 5.24.1 and ONNX Runtime 1.32.0. On ONNX Runtime CPU, with every switch on, over 64 and 256 random tokens and 16 prompts, the largest differences from PyTorch float32 were 2.0e-5 in attention weights and 6.9e-6 in next-token probabilities. With parts switched off, compared with PyTorch computing the same thing another way (a head's slice of the output projection set to zero, a part's output projection set to zero, or the layer taken out of the model), they were 2.0e-5 and 4.3e-6. The top 10 next tokens matched every time. The logit lens, read at the first, a middle and the last token of 64 and 256 random tokens and of a check prompt, with every switch on and with four heads off, was within 4.5e-6 of PyTorch computing it the same way, with the same top 10 next tokens in every row apart from tokens whose probabilities differ by less than 1e-5, and its last row equal to the logits.

## License

MIT, as OpenAI published it (their modified MIT license is in `LICENSE`). OpenAI asks that you use GPT-2 responsibly and clearly indicate content created with it.
