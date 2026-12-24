# FutureInference

Proof of concept: running an LLM entirely on CPU — no GPU required.

## What this demonstrates

- **Model**: [TinyLlama-1.1B-Chat](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) quantized to Q4_K_M (~638 MB)
- **Runtime**: [ctransformers](https://github.com/marella/ctransformers) (Python bindings for llama.cpp)
- **Hardware**: Tested on 5 CPU cores / 6 GB RAM — model loads in ~2s, generates ~50 tokens/s
- **No GPU**: `gpu_layers=0` ensures everything runs on CPU

## Quick start

```bash
pip install -r requirements.txt
python inference.py "What is the capital of France?"
```

## Usage

```bash
# Basic usage
python inference.py "Your prompt here"

# With custom max tokens
python inference.py "Write a haiku about coding" 64
```

## How it works

1. Downloads a pre-quantized GGUF model from HugFace Hub (cached locally after first run)
2. Loads it with `ctransformers` using `gpu_layers=0` (CPU-only mode)
3. Runs inference using llama.cpp's optimized CPU kernels (AVX2/AVX-512)

## Model options

Any GGUF-formatted model compatible with llama.cpp will work. Smaller quantizations
(Q4_K_M, Q5_K_M) trade quality for speed and memory. For this sandbox (~6GB RAM),
models up to ~3B parameters at Q4 quantization are feasible.

| Model | Size (Q4_K_M) | RAM needed |
|-------|--------------|------------|
| TinyLlama-1.1B | ~638 MB | ~1.5 GB |
| Qwen2.5-0.5B | ~469 MB | ~1 GB |
| Phi-3-mini-3.8B | ~2.2 GB | ~4 GB |
| Llama-3.2-3B | ~2.0 GB | ~4 GB |
