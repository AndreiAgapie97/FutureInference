#!/usr/bin/env python3
"""CPU-only LLM inference proof of concept using ctransformers.

Runs TinyLlama-1.1B (quantized to Q4_K_M, ~638MB) entirely on CPU.
No GPU required. Tested on 5 cores / 6GB RAM.
"""

import os
import sys
import time

from ctransformers import AutoModelForCausalLM
from huggingface_hub import hf_hub_download

MODEL_REPO = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
MODEL_FILE = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
SYSTEM_PROMPT = "You are a helpful assistant."


def get_model_path() -> str:
    """Download (or retrieve from cache) the GGUF model file."""
    return hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)


def format_chat(prompt: str) -> str:
    """Format a prompt using TinyLlama's chat template."""
    return (
        f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
        f"<|user|>\n{prompt}</s>\n"
        f"<|assistant|>\n"
    )


def main() -> None:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Explain quantum computing in one sentence."
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 256

    print(f"Model: {MODEL_REPO}/{MODEL_FILE}")
    model_path = get_model_path()
    size_mb = os.path.getsize(model_path) / 1024 / 1024
    print(f"Size: {size_mb:.1f} MB (quantized Q4_K_M)")

    start = time.time()
    llm = AutoModelForCausalLM.from_pretrained(
        model_path,
        model_type="llama",
        gpu_layers=0,
    )
    print(f"Loaded in {time.time() - start:.1f}s (CPU only, gpu_layers=0)")

    print(f"\nPrompt: {prompt}")
    print("-" * 60)

    start = time.time()
    response = llm(
        format_chat(prompt),
        max_new_tokens=max_tokens,
        temperature=0.7,
        top_p=0.9,
        stop=["</s>"],
    )
    elapsed = time.time() - start

    print(response.strip())
    print("-" * 60)
    print(f"Generated in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
