# Context Lab

A web app that runs a real language model in your browser and shows how changing the context changes what the model predicts and where its attention goes.

**Status:** design stage, no code yet. The full design is in [DESIGN.md](DESIGN.md).

## How it works

```
tools/ (Python, offline)     export each model to ONNX, check it against PyTorch
        │ upload
        ▼
Hugging Face model repos     one per model
        │ downloaded once, then kept in the browser's cache
        ▼
Engine (Web Worker)          Tokenizers.js, onnxruntime-web on WebGPU
        ▲ │ messages
        │ ▼
React page                   prompt editor, tokens, next-token probabilities, attention
```

The site is static files on GitHub Pages and the model runs on your own machine, so nothing you type leaves your browser. Without WebGPU, GPT-2 falls back to the CPU. Model outputs are tested against PyTorch, with the tolerances in DESIGN.md section 16.

## Models

| Model | License | Exported file | Runs on |
|---|---|---|---|
| [GPT-2 small](https://huggingface.co/openai-community/gpt2) | MIT | float32, 499 MB | WebGPU or CPU |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Apache 2.0 | float16 weights, float32 math, 1.2 GB | WebGPU only |

The exported files are on Hugging Face, one public repo per model, each with the model's license and a link to the original: [context-lab-gpt2](https://huggingface.co/rainiew511/context-lab-gpt2) and [context-lab-qwen3-0.6b-base](https://huggingface.co/rainiew511/context-lab-qwen3-0.6b-base).

## Roadmap

0. Model files: export and check both models, upload them.
1. Engine: in-browser inference, an editable prompt, real tokens and next-token probabilities.
2. Attention for a selected head, with each paragraph's share; generating one token at a time.
3. A second prompt and A/B comparison. First public release.
4. Logit lens at a selected position.
5. Later: switching heads off, activation patching, paragraph-removal experiments, saved experiments, larger models.

## License

The code is MIT licensed; see [LICENSE](LICENSE). The models keep their own licenses, listed above.
