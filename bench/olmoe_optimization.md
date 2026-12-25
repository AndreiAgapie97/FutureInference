# OLMoE Q8_0 100 t/s investigation

## Result

**The 100 token/s target was not met.** No tested configuration preserved the complete 16-layer, top-8-of-64-expert Q8_0 model and approached 100 completion tokens/s on this host. This includes fresh prompt processing, KV-cache refill, sampling, detokenization, and the complete HTTP response—not just `llama-bench` token generation.

Some layer-skipping experiments printed numbers above 100 t/s, but their output was repetitive garbage and their perplexity was extreme. They are rejected, not candidate solutions.

The host exposes 5 CPUs, but its cgroup quota is only 4.0 cores (`400000 100000`). It has 5.9 GiB RAM, no swap, and no GPU. Results below use llama.cpp `3eb48dc7ea7bfedc76724ce88c37ac02825f268d`.

## Authoritative full-cycle measurements

`server_cycle_bench.py` starts an authenticated server bound to `127.0.0.1`, uses unique prompts, disables prompt caching globally and per request, and measures wall time through the complete non-streaming `/v1/chat/completions` response. Requests use temperature 0 and seed 42. Each configuration had one warmup and three measured cycles.

Common server arguments:

```text
-t 5 -ngl 0 -c 512 -b 512 -ub 512 -lm mmap --no-host --no-repack --poll 50
```

| Configuration | Prompt + completion tokens | Completion t/s | Total prompt+completion t/s |
|---|---:|---:|---:|
| Q8_0 baseline | 28 + 64 | 5.19, 4.66, 4.30 | 7.46, 6.70, 6.18 |
| Q8_0 long prompt | 127 + 64 | 4.23, 4.32, 4.01 | 12.63, 12.89, 11.95 |
| Q8_0 long prompt, flash attention | 127 + 64 | 4.28, 4.51, 3.94 | 12.79, 13.45, 11.76 |
| Experimental exact AVX-512 Q8_0 kernel | 28 + 64 | 5.19, 4.86, 4.63 | 7.46, 6.99, 6.65 |
| Experimental AVX-512 hybrid kernel | 28 + 64 | 4.65, 4.57, 4.59 | 6.69, 6.57, 6.60 |

The baseline generated a coherent Rayleigh-scattering answer. Flash attention did not materially improve either short- or long-prompt cycles. The correct AVX-512 variant was effectively tied with baseline; the hybrid was slower. Both experiments were reverted.

For diagnostic comparison only, repeated `llama-bench -p 128 -n 64 -r 3` measured:

| Model/config | PP t/s | TG t/s |
|---|---:|---:|
| Qwen0.5 Q4_K_M | 361.83 | 52.89 ± 3.02 |
| Qwen1.5 Q4_K_M | 165.05 | 22.17 ± 0.96 |
| Qwen1.5 Q8_0 | 121.68 | 14.44 ± 0.26 |
| OLMoE Q4_K_M | 115.62 | 28.80 ± 0.50 |
| OLMoE Q8_0 mmap/no-host/no-repack | 33.49 | 8.76 ± 0.57 |

Thus 100 t/s requires about 11.4× the Q8_0 OLMoE microbenchmark and 1.89× even the best dense microbenchmark. Microbenchmark TG is not used as the headline full-cycle metric.

## Quality constraints

Perplexity on `bench/agent.py` with context 512 gave Q8_0 top-8 PPL `2.4500 ± 0.16309` and Q4_K_M PPL `2.4558 ± 0.16351`.

Changing routing damages quality:

| Experts used | PPL |
|---:|---:|
| 1 | 561.7569 ± 106.97276 |
| 2 | 6.9470 ± 0.82198 |
| 4 | 2.9928 ± 0.24832 |
| 8 (intact model) | 2.4500 ± 0.16309 |

Top-1 reached at most about 30.70 completion t/s in the short runtime sweep while remaining qualitatively invalid. Layer skipping produced numerical 112–306 t/s results only with repetitive nonsense; measured PPL values included `58400` for full top-8/layer-limit 1 and `243338.8` for top-1/layer-limit 1. These experimental patches are not included as valid inference paths.

## Other approaches tested

- **Runtime flags:** repacking, host buffers, polling, thread counts, flash attention, KV Q8/Q4, and lazy-mode changes produced no meaningful winner.
- **Direct I/O:** model loading failed because the requested 7017.29 MB allocation and 7358160896-byte CPU buffer exceeded the memory limit.
- **Alternative builds:** AVX2 and OpenMP-free builds were slightly worse. `--prio 1` was denied by the OS.
- **Speculative decoding:** top-1, top-2, and Q4 draft models were all substantially slower, including split target/draft thread configurations.
- **Continuous batching:** aggregate completion throughput reached only 6.30–7.35 t/s at parallelism 2, 9.77–10.56 at 4, 12.28–15.25 at 8, 14.52–20.11 at 16, and 16.13–17.72 at 32 with shorter 32-token requests. Latency rose sharply with parallelism.
- **AVX-512 Q8_0 dot product:** the final exact two-VNNI formulation passed 34,000 randomized full-range differential trials covering 1–17 blocks, odd tails, scales, zeros, and `-128`, plus `test-quantize-fns`. It did not improve full-cycle throughput enough to retain. An earlier wide-load layout bug was caught by the independent scalar test and fixed before the valid measurement.

## Router locality and prefetching

The evaluation-callback harness in `tools/moe_harness.cpp` records `ffn_moe_topk-*` and `ffn_moe_probs-*` using GGML tensor strides. The traced and untraced outputs matched, and the harness passed AddressSanitizer after fixing strided tensor reads.

The full Q8_0 trace covers 3 measured cycles, 16 layers, 3024 generation rows, and 24192 token-layer expert requests:

- Adjacent expert-set overlap: `0.46497`.
- Exact expert-set match rate: `0.00907`.
- Previous-token probability mass on current experts: `0.27775`.
- Current top-1 reuse rate: `0.68952`.
- Mean router entropy: `3.73365`; effective expert count: `42.93`.

| Expert cache capacity per layer | LRU hit rate | Offline-optimal hit rate |
|---:|---:|---:|
| 1 | 0.0027 | 0.0027 |
| 2 | 0.0081 | 0.0830 |
| 4 | 0.0394 | 0.2670 |
| 8 | 0.3321 | 0.5186 |
| 16 | 0.5708 | 0.7226 |
| 32 | 0.8084 | 0.8688 |

This shows useful I/O locality but not an 11× compute-speed opportunity. Even an offline-optimal 8-expert cache improves hit rate by only `0.18651` over LRU. Trace-enabled timings include tracing overhead and are not performance baselines.

## Reproduce

Run from the repository root, replacing `MODEL` and the server path as needed:

```bash
python3 bench/server_cycle_bench.py \
  --model "$MODEL" --cycles 3 --warmup 1 --max-tokens 64 \
  --server /tmp/llama.cpp/build/bin/llama-server \
  --output /tmp/server-cycle.json -- \
  -t 5 -ngl 0 -c 512 -b 512 -ub 512 \
  -lm mmap --no-host --no-repack --poll 50

python3 bench/server_batch_bench.py \
  --model "$MODEL" --parallel 16 --rounds 3 \
  --warmup-rounds 1 --max-tokens 64 \
  --output /tmp/server-batch-p16.json -- \
  -t 5 -ngl 0 -c 512 -b 512 -ub 512 \
  -lm mmap --no-host --no-repack --poll 50

python3 bench/analyze_moe_trace.py \
  /tmp/moe-full-trace.jsonl \
  --output /tmp/moe-full-trace-analysis.json
```

Both server scripts generate a random temporary API key, store it in a mode-0600 temporary file, and bind only to loopback. Do not expose these test servers publicly.

Machine-readable values are in [`olmoe_optimization_results.json`](olmoe_optimization_results.json).
