# Custom Q8_0 MoE engine

## Result

The custom engine produces a **real large-batch speedup while preserving the exact Q8_0 weights and measured quality**. It does **not** reach 100 t/s for single-sequence generation.

- `llama-bench` prompt processing: **33.49 → 47.07 t/s** (**1.41×**).
- Controlled 127-token refill: **27.96–28.79 → 43.06–52.86 prompt t/s**.
- Full 127+64-token HTTP cycles: **12.11–12.64 → 13.21–14.11 total t/s**.
- Perplexity pass: **27.57s → 14.85s** (**1.86×**), with PPL **2.4500 → 2.4445**, within measured noise.
- 16-sequence aggregate completion throughput: **17.01 → 18.93 t/s mean** (**1.11×**), with substantial round variance.
- Short 28+64-token full cycles: **4.72 → 5.17 completion t/s mean**. This remains far below 100 t/s.

Unlike the earlier runtime-flag sweep, this changes the expert computation itself: routed activations and weights are tiled, reused across rows, and computed with a dedicated Q8_0 VNNI microkernel.

## Implementation

[`patches/q8-tiled-moe.patch`](../patches/q8-tiled-moe.patch) applies to llama.cpp commit `3eb48dc7ea7bfedc76724ce88c37ac02825f268d` and changes four files:

- `ggml/src/ggml-cpu/tiled/tiled.cpp`
- `ggml/src/ggml-cpu/tiled/tiled-kernel.cpp`
- `ggml/src/ggml-cpu/tiled/tiled-kernel.h`
- `tests/test-tiled-mulmat.cpp`

The patch adds Q8_0 to the existing tiled dense and `MUL_MAT_ID` paths rather than creating a separate model format. Expert selection, all 16 layers, top-8-of-64 routing, and the GGUF weights are unchanged.

Q8_0 needs different treatment from the existing K-quant tiles: every 32 values has an independent floating-point scale on both the weight and activation sides. The new tile layout preserves those scales. The AVX-512 VNNI microkernel computes biased unsigned weights × signed activations, applies the exact `128 * sum(activation)` correction, and then applies both floating-point scales per subblock. Activation sums are also computed with SIMD rather than scalar loops.

The optimized path requires AVX-512 VNNI, VL, and DQ. Unsupported configurations and repacked-weight buffers fall back to stock. MoE experts with at least two routed rows can use the new path; one-row decode stays on stock because forced one-row tiling measured only **3.92–3.95 completion t/s**.

## Controlled performance results

All full-cycle tests use unique prompts, disabled prompt caches, temperature 0, seed 42, an authenticated loopback server, and wall time through the complete non-streaming response. Each configuration has one warmup and three measured cycles.

Common server arguments:

```text
-t 5 -ngl 0 -c 512 -b 512 -ub 512 -lm mmap --no-host --no-repack --poll 50
```

### Microbenchmark

`llama-bench -p 128 -n 64 -r 3`:

| Build | PP t/s | TG t/s |
|---|---:|---:|
| Stock | 33.49 ± 4.17 | 8.76 ± 0.57 |
| Custom | **47.07 ± 1.30** | 9.24 ± 0.25 |

Single-row generation remains on the stock path, so the TG difference is run variance rather than evidence of a new decode kernel win.

### Full HTTP cycles

| Prompt + completion | Build | Prompt t/s | Completion t/s | Total t/s |
|---|---|---:|---:|---:|
| 28 + 64 | Stock | 9.15–12.00 | 4.30–5.19 | 6.18–7.46 |
| 28 + 64 | Custom | 13.58–14.86 | 5.02–5.44 | 7.21–7.82 |
| 127 + 64 | Stock | 27.96–28.79 | 4.06–4.24 | 12.11–12.64 |
| 127 + 64 | Custom | **43.06–52.86** | 4.42–4.73 | **13.21–14.11** |

The long-prompt runs use the identical checked-in [`olmoe_long_prompt.txt`](olmoe_long_prompt.txt), producing 127 prompt tokens including the per-cycle suffix. The custom build reduces prompt time from `4411.8–4542.6 ms` to `2402.7–2949.7 ms`.

### Continuous batching

Sixteen concurrent unique requests, 64 completion tokens each, three measured rounds:

| Build | Aggregate completion t/s | Mean | Aggregate total t/s |
|---|---|---:|---:|
| Stock | 20.04, 16.98, 14.02 | 17.01 | 20.15–28.81 |
| Custom | 19.81, 20.36, 16.61 | **18.93** | 23.88–29.27 |

The shared cgroup-quota host produces substantial variance, so this is a modest measured improvement, not a guaranteed per-request latency win.

## Quality and correctness

Matched `llama-perplexity` runs on `bench/agent.py`:

| Build | Chunk PPL values | Final PPL | Elapsed |
|---|---|---:|---:|
| Stock | 2.6469, 2.5731, 2.4500 | 2.4500 ± 0.16309 | 27.57s |
| Custom | 2.6444, 2.5672, 2.4445 | **2.4445 ± 0.16212** | **14.85s** |

Generated Rayleigh-scattering answers remain coherent. Accumulation order differs from stock, so the patch does not claim bit-identical logits or text.

Verification completed:

- Dense and routed-expert Q8_0 tests, including direct Q8_0 activations.
- Single-token, 8/16-row narrow, ragged, long-reduction, and multi-window cases.
- Existing tiled-matmul suite.
- Release and ASan/UBSan `--q8-only --fuzz` suites.
- Worst observed absolute error versus stock: `0.000168`.
- Patch applies to a clean worktree and reproduces the tested diff byte-for-byte.

The full sanitizer suite also encounters a **pre-existing, unrelated** misaligned `uint32_t` load in the IQ3_XXS unpacker at `tiled.cpp:421`. The Q8-only sanitizer mode isolates this patch from that upstream issue.

## Second-model compatibility

A separate 12-layer, 2-expert Q8_0 model also passed. Prompt processing increased from **676.04 to 1646.01 t/s**, and the perplexity pass dropped from **3.09s to 1.14s** with PPL within noise. Disabling tiling reproduced stock output and every PPL chunk exactly. This validates another architecture while retaining the eligibility limits and non-bit-identical accumulation caveat. See [`q8_moe_compatibility.md`](q8_moe_compatibility.md).

## Build and reproduce

Apply the patch to a clean llama.cpp worktree at the commit named above, then build:

```bash
cmake -S /tmp/llama.cpp -B /tmp/llama-moe-build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build /tmp/llama-moe-build -j5 \
  --target llama-server llama-perplexity llama-bench test-tiled-mulmat

/tmp/llama-moe-build/bin/test-tiled-mulmat --q8-only --fuzz
```

Run the controlled long-prompt cycle from the FutureInference repository root:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf
PROMPT="$(cat bench/olmoe_long_prompt.txt)"

python3 bench/server_cycle_bench.py \
  --model "$MODEL" --prompt "$PROMPT" \
  --cycles 3 --warmup 1 --max-tokens 64 \
  --server /tmp/llama-moe-build/bin/llama-server \
  --output /tmp/server-cycle-custom-long.json -- \
  -t 5 -ngl 0 -c 512 -b 512 -ub 512 \
  -lm mmap --no-host --no-repack --poll 50
```

Exact values and provenance are in [`olmoe_custom_engine_results.json`](olmoe_custom_engine_results.json).
