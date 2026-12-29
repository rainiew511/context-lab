# Context Lab

A web app that runs a real language model in your browser and shows how changing the context changes what the model predicts and where its attention goes.

**Try it:** [rainiew511.github.io/context-lab](https://rainiew511.github.io/context-lab/)

Write a prompt as cards of context and a sentence to finish, copy it as prompt B, change something, and compare each prompt's top guess for the next token, where the chance of the next token went, and where one attention head looks. While the model runs live, click a head's picture in the Attention tab to switch that head off, or a layer's number to switch off the whole layer, and see how each next word's chance changes. Beside the head pictures, the logit lens shows what the model would guess if it stopped after each layer, with a chart of one word's chance through the layers. A bits switch under the model loads the same model with its weights rounded to 8 or 4 bits, the way smaller copies of models are made for hosting, to see how the rounding changes its answers. The model downloads once (498 MB for GPT-2, 1.2 GB for Qwen) and then loads from the browser's cache. The full design is in [DESIGN.md](DESIGN.md).

## How it works

```
tools/ (Python, offline)     export each model to ONNX, round it to 8 and 4 bits, check them against PyTorch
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

The site is static files on GitHub Pages and the model runs on your own machine, so nothing you type leaves your browser unless you ask the help chat. Without WebGPU, GPT-2 falls back to the CPU. Model outputs are tested against PyTorch, with the tolerances in DESIGN.md section 16.

## Help chat

The round Shiba Inu button at the bottom right opens the Context Lab assistant, a chat that answers questions about Context Lab and about what your page shows. Each question goes to OpenAI's gpt-6-luna with your prompts and a written description of the page, through a small Cloudflare Worker in `help-chat/` that holds the API key and allows each visitor 20 questions an hour. The Worker keeps no questions or answers; OpenAI keeps API traffic for up to 30 days to check for abuse and doesn't train on it. DESIGN.md sections 14 and 15 describe the Worker and how to publish it.

## Models

| Model | License | Exported file | Runs on |
|---|---|---|---|
| [GPT-2 small](https://huggingface.co/openai-community/gpt2) | MIT | float32, 498 MB | WebGPU or CPU |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Apache 2.0 | float16 weights, float32 math, 1.2 GB | WebGPU only |

The exported files are on Hugging Face, one public repo per model, each with the model's license and a link to the original: [context-lab-gpt2](https://huggingface.co/rainiew511/context-lab-gpt2) and [context-lab-qwen3-0.6b-base](https://huggingface.co/rainiew511/context-lab-qwen3-0.6b-base). Each repo also holds the model in 8 and 4 bits, its weights rounded after training in groups of 32 with ONNX Runtime's weight quantizer: 297 MB and 235 MB for GPT-2, and 982 MB and 684 MB for Qwen.

## Run it locally

With Node 22.12 or newer:

```
cd frontend
npm ci
npm run dev
```

Then open http://localhost:5173/context-lab/. `npm test` runs the unit tests, and `npm run test:browser` runs the browser tests in the installed Chrome, which download both models the first time.

## Roadmap

0. Model files: export and check both models, upload them.
1. Engine: in-browser inference, an editable prompt, real tokens and next-token probabilities.
2. Attention for a selected head, with each paragraph's share; generating one token at a time.
3. A second prompt and A/B comparison. First public release.
4. A help chat that answers questions about the page.
5. Switching off a layer or head, to see how the next word's chances change without it.
6. Logit lens at a selected position.
7. GPT-2 and Qwen in fewer bits per weight, to see how rounding the weights changes the answers.
8. Later: activation patching, paragraph-removal experiments, saved experiments, larger models.

The first release covers steps 0 to 3.

## License

The code is MIT licensed; see [LICENSE](LICENSE). The models keep their own licenses, listed above.
