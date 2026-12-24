#!/usr/bin/env python3
"""Model specifications and llama.cpp paths."""

import os
from dataclasses import dataclass
from pathlib import Path

LLAMA_CPP_BUILD = "/tmp/llama.cpp/build/bin"
LLAMA_SERVER = f"{LLAMA_CPP_BUILD}/llama-server"
LLAMA_CLI = f"{LLAMA_CPP_BUILD}/llama-cli"
LLAMA_BENCH = f"{LLAMA_CPP_BUILD}/llama-bench"
LLAMA_PERPLEXITY = f"{LLAMA_CPP_BUILD}/llama-perplexity"

CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass
class ModelSpec:
    name: str
    repo: str
    filename: str
    params_b: float
    quant: str

    @property
    def path(self) -> str:
        repo_path = CACHE_DIR / f"models--{self.repo.replace('/', '--')}"
        for snapshot in repo_path.glob("snapshots/*/"):
            f = snapshot / self.filename
            if f.exists():
                return str(f)
        raise FileNotFoundError(f"Model not found: {self.repo}/{self.filename}")

    @property
    def size_mb(self) -> float:
        return os.path.getsize(self.path) / 1024 / 1024

    @property
    def id(self) -> str:
        return f"{self.name}-{self.quant}"


MODELS = [
    ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf", 0.5, "Q8_0"),
    ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf", 0.5, "Q4_K_M"),
    ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q8_0.gguf", 1.5, "Q8_0"),
    ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1.5, "Q4_K_M"),
    ModelSpec("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q8_0.gguf", 3.0, "Q8_0"),
    ModelSpec("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf", 3.0, "Q4_K_M"),
    ModelSpec("llama-3.2-1b", "bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q8_0.gguf", 1.0, "Q8_0"),
    ModelSpec("llama-3.2-1b", "bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf", 1.0, "Q4_K_M"),
    ModelSpec("llama-3.2-3b", "bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q8_0.gguf", 3.0, "Q8_0"),
    ModelSpec("llama-3.2-3b", "bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", 3.0, "Q4_K_M"),
]

# Recommended model for agentic coding + Blender on 5 cores / 5.6GB RAM
RECOMMENDED = next(m for m in MODELS if m.id == "qwen2.5-1.5b-Q8_0")
