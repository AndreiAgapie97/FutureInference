# FutureInference

**CPU-only LLM inference for agentic coding and Blender script generation.**

Maps the Pareto frontier of speed vs quality for running LLMs without a GPU, targeting near-lossless (Q8_0) inference on commodity hardware.

## Hardware Tested

- **CPU**: Intel Xeon Platinum 8581C @ 2.30GHz (5 visible CPUs, 4.0-core cgroup quota)
- **RAM**: 5.6 GB available
- **OS**: Linux x86_64
- **Runtime**: llama.cpp (built from source with `-DGGML_NATIVE=ON`)

## Pareto Frontier Results

### Speed vs Quality Tradeoff

| Model | Quant | Size | TG t/s | PPL ↓ | RAM | Frontier |
|-------|-------|------|--------|-------|-----|----------|
| qwen2.5-0.5b | Q4_K_M | 469 MB | **54.8** | 1.304 | OK | ✓ |
| qwen2.5-0.5b | Q8_0 | 644 MB | 43.2 | 1.279 | OK | ✓ |
| llama-3.2-1b | Q4_K_M | 770 MB | 33.0 | 1.301 | OK | |
| llama-3.2-1b | Q8_0 | 1260 MB | 20.4 | 1.297 | OK | |
| qwen2.5-1.5b | Q4_K_M | 1066 MB | 26.0 | 1.246 | OK | ✓ |
| **qwen2.5-1.5b** | **Q8_0** | **1807 MB** | **14.9** | **1.218** | **OK** | **✓** |
| qwen2.5-3b | Q4_K_M | 2007 MB | 13.4 | 1.217 | OK | ✓ |
| llama-3.2-3b | Q4_K_M | 1926 MB | 12.2 | 1.248 | OK | |
| qwen2.5-3b | Q8_0 | 3449 MB | 7.9 | 1.214 | **OOM** | |
| llama-3.2-3b | Q8_0 | 3263 MB | 7.8 | 1.252 | **OOM** | |

**TG t/s** = token generation throughput (higher = faster). **PPL** = perplexity on code (lower = better).

### Key Findings

1. **Qwen2.5 dominates Llama-3.2** on code perplexity at every size. No Llama model makes the frontier.

2. **Q8_0 > Q4_K_M** on quality (lower PPL) but 30-50% slower. For "fast lossless", Q8_0 at 0.5B-1.5B is the sweet spot.

3. **3B Q8_0 OOMs** on 5.6GB RAM. Maximum viable Q8_0 is 1.5B (~1.8GB weights + KV cache + overhead).

4. **Diminishing returns**: 1.5B Q8_0 (PPL 1.218) is within 0.3% of 3B Q8_0 (PPL 1.214) but 2x faster and fits in RAM.

5. **Usability threshold**: ≥10 TG t/s for interactive agentic coding. All frontier points clear this bar.

### Recommendation

**`qwen2.5-1.5b-Q8_0`** — the Pareto optimal choice for agentic coding + Blender on this hardware:
- 14.9 TG t/s (usable for interactive work)
- PPL 1.218 (near 3B quality)
- 1.8GB RAM (leaves room for KV cache + OS)
- Q8_0 near-lossless quantization
- Tool calling: confirmed working
- Blender script generation: confirmed working

## OLMoE MoE Proof of Concept

Tested `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF` on the same 5-core, 5.9 GiB RAM host with no swap or GPU, using llama.cpp build `3eb48dc`.

| Model | File size | Loading configuration | PP t/s | TG t/s | Peak RSS |
|-------|----------:|-----------------------|-------:|-------:|---------:|
| Q4_K_M | 3.92 GiB | auto, host buffer, repack | 96.59 | 26.55 | 3.88 GiB |
| Q8_0 | 6.85 GiB | mmap, no host buffer, no repack | 28.57 | 8.17 | 3.87 GiB |
| Q8_0 | 6.85 GiB | Same, with explicit `-ncmoe 0` | 27.43 | 8.90 | 3.87 GiB |

The 6.85 GiB Q8_0 model completed both the benchmark and a 48-token instruct-generation smoke test; the latter peaked at 3.88 GiB RSS and produced a coherent Rayleigh-scattering answer before reaching the token limit.

These are single-run measurements, not statistically robust comparisons. The Q4_K_M and Q8_0 configurations differ, and explicit `-ncmoe 0` matches the default on this CPU-only build rather than enabling a distinct maximum-offload mode. The mmap result demonstrates demand paging with a model larger than RAM; it is not a controlled cold-cache SSD or Direct I/O benchmark.

Reproduce the Q8_0 benchmark with:

```bash
GGML_CPU_REPACK=OFF /tmp/llama.cpp/build/bin/llama-bench \
  -m /path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf \
  -t 5 -ngl 0 -p 128 -n 64 -r 1 \
  --no-host 1 -lm mmap --repack 0
```

Raw measurements, the generation prompt and output, and limitations are in [`bench/olmoe_results.json`](bench/olmoe_results.json).

### Full-cycle 100 t/s investigation

The follow-up optimization sweep **did not reach 100 t/s with the intact Q8_0 top-8 model**. Three fresh-prompt, 64-token HTTP cycles measured **4.30–5.19 completion t/s** and **6.18–7.46 total prompt+completion t/s**. With a 127-token prompt, total throughput reached **11.95–12.89 t/s**, or **11.76–13.45 t/s** with flash attention; completion throughput remained about 4 t/s.

Runtime flags, Direct I/O, alternative builds, speculative decoding, continuous batching, router-cache analysis, reduced routing, layer skipping, and an experimental AVX-512 Q8_0 kernel were tested. Numerical results above 100 t/s came only from layer-skipping configurations that generated nonsense and destroyed perplexity; they are not valid optimizations. The correct AVX-512 kernel was tied with baseline and was reverted.

See [`bench/olmoe_optimization.md`](bench/olmoe_optimization.md) for the complete results and reproduction commands, and [`bench/olmoe_optimization_results.json`](bench/olmoe_optimization_results.json) for machine-readable measurements.

### Custom Q8_0 MoE engine

A dedicated tiled Q8_0 expert kernel now provides a measured large-batch improvement without changing the model weights or top-8 routing:

- Prompt processing increased from **33.49 to 47.07 t/s** in `llama-bench`.
- Controlled 127-token refill increased from **27.96–28.79 to 43.06–52.86 prompt t/s**.
- The perplexity pass dropped from **27.57s to 14.85s**, with PPL **2.4500 → 2.4445** (within noise).
- Sixteen-sequence aggregate completion throughput increased from **17.01 to 18.93 t/s mean**.

Single-sequence generation remains far below 100 t/s; short full cycles measured **5.02–5.44 completion t/s**. Forced one-row tiling was slower and remains disabled by default. The kernel uses AVX-512 VNNI and falls back to stock on unsupported configurations.

See [`bench/olmoe_custom_engine.md`](bench/olmoe_custom_engine.md) for implementation details and reproduction steps, [`bench/olmoe_custom_engine_results.json`](bench/olmoe_custom_engine_results.json) for exact measurements, and [`patches/q8-tiled-moe.patch`](patches/q8-tiled-moe.patch) for the apply-checked llama.cpp patch.

A second architecture, `Tiny-Moe.Q8_0.gguf` with 12 layers and 2 experts, also passed: prompt processing increased from **676.04 to 1646.01 t/s**, and the perplexity pass dropped from **3.09s to 1.14s** with PPL within noise. Disabling tiling reproduced stock output and PPL exactly. This confirms generalization to eligible operators, not universal support for every Q8 MoE; see [`bench/q8_moe_compatibility.md`](bench/q8_moe_compatibility.md).

### Deep memory and graph profile

The follow-up decode profile measured **855.6 MB of active expert weights per token** and found that page faults/reclaim dominate real single-token inference. Best warm full-working-set rounds took **13.41 ms for cache-line reads** and **23.46–23.94 ms for stock dots**, already above the 10 ms/token budget before attention or serving work. Diverse-prompt router traces, prefetch-only A/B tests, residency bounds, and lossless weight-entropy checks did not reveal an intact-model path to 100 t/s. Offline-biased SoA VNNI and expert-major packing prototypes were also rejected as slower or tied. See [`bench/olmoe_memory_graph.md`](bench/olmoe_memory_graph.md) and [`bench/olmoe_memory_graph_results.json`](bench/olmoe_memory_graph_results.json).

### Router-aware reclaim and readahead

A later OLMoE-specific Linux patch combines previous/current router `readahead(2)` with per-token `MADV_DONTNEED` for clean file-backed expert pages. Against the custom tiled-engine control, it achieved:

- Balanced short HTTP: **9.49 → 10.56 total t/s mean** (**+11.32%**), with completion throughput **3.45 → 3.84 t/s**.
- Four prompt domains: **10.12 → 11.55 total t/s mean** (**+14.07%**), with identical generated outputs in each mode pair.
- Sixteen sequences with 32 completion tokens: **26.58 → 30.81 aggregate completion t/s** (**+15.88%**).
- Identical release PPL **2.4445 ± 0.16212** in modes 0, 2, and 5; final ASan/UBSan perplexity and HTTP checks passed.

This is a real double-digit improvement in the controlled short, diverse, and batch tests, but **100 t/s remains unmet**, especially for single-sequence generation. Long single-sequence HTTP results are noisy and retained as counterexamples. The mechanism is OLMoE-specific, defaults to mode 2 on Linux, and can be disabled with `LLAMA_MOE_ADVICE=0`; it is not universal “any Q8 MoE” support.

See [`bench/olmoe_reclaim_readahead.md`](bench/olmoe_reclaim_readahead.md), [`bench/olmoe_reclaim_readahead_results.json`](bench/olmoe_reclaim_readahead_results.json), and [`patches/olmoe-reclaim-readahead.patch`](patches/olmoe-reclaim-readahead.patch).

### Exact low-rank factorization probe

A new exact-structure experiment tested whether dequantized expert matrices or cross-expert differences had useful low-rank structure. Across all 48 projections, **1,152/1,152 modular determinants were nonzero**; every sampled matrix had **rank ≥1023 of 1024**. This rejects exact low-rank/shared-base factorization for the tested matrices, so no inference variant was built and the speed numbers are unchanged. See [`bench/olmoe_exact_rank.md`](bench/olmoe_exact_rank.md) and [`bench/olmoe_exact_rank_results.json`](bench/olmoe_exact_rank_results.json).

### Exact sparse-plus-low-rank probe

A follow-up tested exact `W = L + S` decompositions with largest-magnitude sparse residuals. All **672 projection/mode/removal groups** retained **rank ≥129**, even after 90% removal. With only 1% residual, the optimistic compute-only ceiling is **5.026× individual** or **3.087× shared-base**, far below the required 25×. No inference variant was built. See [`bench/olmoe_sparse_rank.md`](bench/olmoe_sparse_rank.md) and [`bench/olmoe_sparse_rank_results.json`](bench/olmoe_sparse_rank_results.json).

### Exact Kronecker-structure probe

Another exact route tested `W = A ⊗ B` and sums of Kronecker products across every divisor factor pair. All **8,640 factor groups** had nonzero rearranged-rank proofs across **144,000 cases**. The best optimistic storage reduction is **20.6869×**, still below the required 25× before overhead. No inference variant was built. See [`bench/olmoe_kronecker_rank.md`](bench/olmoe_kronecker_rank.md) and [`bench/olmoe_kronecker_rank_results.json`](bench/olmoe_kronecker_rank_results.json).

### Direct hybrid compounding test

A combined `W = K + S` experiment tested Kronecker compression plus sparse residuals rather than rejecting each route independently. All **19,200 eligible groups** retained the same rank bound as pure Kronecker, so the best bound **fell to 17.1409×** after residual storage was included. Even pure Kronecker times the strongest measured paging factor is only **23.5977×**, an arithmetic illustration rather than an end-to-end result. See [`bench/olmoe_hybrid_rank.md`](bench/olmoe_hybrid_rank.md) and [`bench/olmoe_hybrid_rank_results.json`](bench/olmoe_hybrid_rank_results.json).

### Machine-interface-driven adaptive reclaim

Direct syscalls showed that hardware PMU events and physical PFNs are unavailable, but software fault counters and worker-inclusive cgroup refault telemetry work. Two opt-in controllers used `memory.current`, `memory.max`, `pgmajfault`, and `workingset_refault_file` to drive reclaim. Mode 8 had mixed ordered pairs (**+10.61% / −1.29%**). Mode 9's four normalized pairs were **+3.36%, +1.97%, +0.78%, and −0.87%**, with only **+1.30% pooled** across complete prompt+completion HTTP cycles. Both were rejected as replacements for the validated mode-2 default; the experimental patch and all per-request data are retained for reproducibility. See [`bench/olmoe_adaptive_reclaim.md`](bench/olmoe_adaptive_reclaim.md), [`bench/olmoe_adaptive_reclaim_results.json`](bench/olmoe_adaptive_reclaim_results.json), and [`tools/machine_interface_probe.cpp`](tools/machine_interface_probe.cpp).

## Project Structure

```
bench/
├── models.py              # Model specs and llama.cpp paths
├── pareto.py              # Pareto frontier analysis + ASCII visualization
├── agent.py               # Tool-calling agent demo
├── blender_gen.py         # Blender script generator demo
├── speed_results.json     # Raw speed benchmark data
├── perplexity_results.json # Raw perplexity data
└── pareto_frontier.json   # Analyzed frontier data
```

## Usage

### Prerequisites

```bash
# Build llama.cpp from source
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
cd /tmp/llama.cpp
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```

### Run Pareto Analysis

```bash
cd bench
python3 pareto.py
```

### Run Tool-Calling Agent

```bash
python3 agent.py "List files in the current directory"
python3 agent.py "Read the README and summarize it"
```

### Generate Blender Scripts

```bash
python3 blender_gen.py "a red cube and a blue sphere with a camera"
python3 blender_gen.py "a torus knot with a sun light and orbiting camera"
```

### Run Individual Inference

```bash
# Using llama-server directly
/tmp/llama.cpp/build/bin/llama-server \
  -m ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct-GGUF/snapshots/*/qwen2.5-1.5b-instruct-q8_0.gguf \
  -t 5 -ngl 0 --port 8080

# Then send requests
curl http://127.0.0.1:8080/completion -H "Content-Type: application/json" \
  -d '{"prompt": "Write a Python hello world", "n_predict": 128}'
```

## Methodology

### Speed Benchmark
- Tool: `llama-bench` with `-p 128 -n 64 -r 1`
- Measures prompt processing (PP) and token generation (TG) throughput
- 5 threads, CPU-only (`-ngl 0`)

### Quality Benchmark
- Tool: `llama-perplexity` on a Python code sample (~1350 tokens)
- Lower perplexity = better code modeling
- Context size: 512 tokens

### Tool Calling Test
- Prompt: JSON-mode tool call with 4 available tools
- Pass criteria: valid JSON with `tool` and `arguments` keys

### Blender Test
- Prompt: generate a Blender Python script with cube, sphere, cone, light, camera
- Pass criteria: 6/6 checks (bpy import, cube, sphere, cone, light, camera)

## Download Models

```bash
python3 -c "
from huggingface_hub import hf_hub_download
models = [
    ('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q8_0.gguf'),
    ('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_k_m.gguf'),
    ('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q8_0.gguf'),
    ('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf'),
    ('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q8_0.gguf'),
    ('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf'),
    ('bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q8_0.gguf'),
    ('bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf'),
    ('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Llama-3.2-3B-Instruct-Q8_0.gguf'),
    ('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
]
for repo, fn in models:
    hf_hub_download(repo_id=repo, filename=fn)
    print(f'Downloaded: {fn}')
"
```
