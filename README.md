# Context Lab

A web app that runs a real language model in your browser and shows how changing the context changes what the model predicts and where its attention goes.

It's in the design stage; the full design is in [DESIGN.md](DESIGN.md). The plan: GPT-2 small (MIT) and Qwen3-0.6B-Base (Apache 2.0), exported to ONNX and run with onnxruntime-web on WebGPU, with a CPU fallback for GPT-2.
