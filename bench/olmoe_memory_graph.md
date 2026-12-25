# OLMoE Q8_0 deep memory and computation-graph profile

## Result

**The 100 token/s target is not supported by any measured intact-model path on this host.** The deeper investigation changed the diagnosis: single-token decode is dominated by expert-weight delivery, page faults, and reclaim—not by missing SIMD instructions, SWIGLU, or graph-barrier overhead alone. This ceiling does not mean that further incremental improvement is impossible.

Two runtime patches are retained. The custom tiled engine remains useful for prompt processing and batching, but it does not substantially improve one-row decode. A later router-aware reclaim/readahead patch does improve full-cycle and batch throughput:

- Microbenchmark prompt processing: **33.49 → 47.07 t/s** (**1.41×**).
- Controlled 127-token refill: **27.96–28.79 → 43.06–52.86 prompt t/s**; perplexity elapsed time **27.57s → 14.85s**.
- Short full-cycle completion throughput: **4.72 → 5.17 t/s mean**.
- Long full-cycle total throughput: **12.11–12.64 → 13.21–14.11 t/s**.
- Single-row decode remains on the stock path because forced one-row tiling was slower.
- Router-aware previous/current readahead plus reclaim: balanced short HTTP **9.4898 → 10.5637 total t/s mean** (**+11.32%**), four-prompt mean **10.1241 → 11.5486** (**+14.07%**), and 16-sequence/32-token aggregate completion **26.5836 → 30.8058 t/s** (**+15.88%**).
- The same advice patch preserved release PPL **2.4445 ± 0.16212** and matching tested outputs, but single-sequence completion remained only **3.84 t/s** in the balanced test and long HTTP runs were noisy.

All results here preserve the complete **16-layer, top-8-of-64-expert Q8_0 model**. Skipping layers/experts or accepting destructive quality loss is outside scope.

## The actual per-token budget

Each token evaluates 16 layers × 8 experts × 3 projections. Gate/up use a 2048×1024 matrix per expert; down uses 1024×2048. A Q8_0 block contains 32 codes plus a 2-byte scale, so `sizeof(block_q8_0) == 34`.

```text
Active weight bytes = 16 * 8 * 3 * (2048 * 1024 / 32) * 34
                    = 855,638,016 bytes/token
Active MACs         = 805,306,368 MACs/token
100 t/s requires    = 85.56 GB/s of expert-weight traffic alone
100 t/s budget      = 10 ms/token before attention, sampling, detokenization, or HTTP
```

The model file is 7,359,943,488 bytes, while the cgroup memory limit is 4,236,247,040 bytes and there is no swap. Demand paging is therefore fundamental to this configuration.

## Measured warm floors on the full expert working set

`tools/gguf_expert_layout.py` extracts 48 real gate/up/down projections and eight deterministic scattered experts per projection. `tools/q8_moe_dot_bench.cpp` reads or computes the resulting **855.6 MB** working set with five threads. The first round is cold and is excluded from the warm summaries below.

| Measurement | Best warm round | Mean of 3 warm rounds | Best implied token/s | Warm major faults |
|---|---:|---:|---:|---:|
| One byte per 64-byte cache line, projection schedule | **13.407 ms**, 63.82 GB/s | 13.749 ms | **74.59** | 0 |
| Stock Q8_0 dot, projection schedule | **23.939 ms**, 35.74 GB/s | 24.902 ms | **41.77** | 0 |
| Stock Q8_0 dot, stock-like per-expert schedule | **23.455 ms**, 36.48 GB/s | 23.742 ms | **42.63** | 0 |

The read test touches one byte in every cache line; it is a memory-system ceiling, not a memcpy benchmark. The dot test calls the same stock `ggml_vec_dot_q8_0_q8_0` used by inference. The dot runs used a captured real decoder activation; the tool also supports a synthetic activation for reproduction.

Cold first rounds took **0.369–0.396s** and caused approximately **8,000 major faults**. Warm rounds had zero major faults and approximately zero system CPU. Thus the floor is not a simulator estimate: it is the measured cost of touching the same full working set without inference's changing routes and faults.

Even the best read-only round exceeds the 10 ms/token budget before any computation or serving work. These are measured floors for this host and access pattern, not a proof about every possible cache state or processor.

## What real decode spends time on

A final 16-token stock run recorded wall time, `getrusage`, `/proc/self/io`, RSS, and resolved GGUF-mapping `smaps` counters without evaluation callbacks:

| Decode tokens | Mean wall ms | Major faults, 4-token total | System CPU s, 4-token total | Minor faults, 4-token total |
|---|---:|---:|---:|---:|
| 0–3 | 259.45 | 4,160 | 2.063 | 29,753 |
| 4–7 | 278.89 | 4,417 | 2.287 | 32,390 |
| 8–11 | 181.84 | 2,254 | 1.381 | 16,777 |
| 12–15 | **144.70** | **1,603** | **0.916** | **11,628** |

The last token took **116.479 ms**, with **281 major faults**, **2,124 minor faults**, **0.146s system CPU**, and **0.342s user CPU** aggregated across workers. System and user CPU can exceed wall time because they sum all threads.

The fresh 18-token prompt took **3.737s**, with **9,716 major faults**, **157,144 minor faults**, and **6.585s system CPU**. Model-mapping RSS was approximately **3.88 GB** afterward and had fallen by **184.8 MB** during the prompt, direct evidence of reclaim under the cgroup limit.

This explains why a standalone dot benchmark can be much faster than inference: repeated warm rounds reuse the same resident working set, while real routing changes the required pages and continually faults/reclaims them.

## Computation-graph findings

A second build recorded thread-0 timestamps inside the unchanged GGML graph loop, separating each node's compute from its following barrier. This avoids the scheduler distortion caused by observing every node through an evaluation callback.

For the second measured decode:

- Wall time: **312.306 ms**.
- Compute nodes: **501**.
- Thread-0 compute: **253.819 ms**; following barriers: **32.752 ms**.
- Gate/up/down compute: **234.750 ms**.
- Gate/up/down including associated barriers: **257.769 ms**.
- All SWIGLU nodes including associated barriers: **0.269 ms**.

Expert projections therefore dominate the graph. SWIGLU/activation fusion addresses a small fraction of the time, and eliminating every graph barrier would still leave the expert-weight and fault problem. A separate OpenMP microbenchmark measured approximately **41 µs/node** with passive barriers versus **0.7 µs/node** with active barriers, but active barriers did not improve end-to-end inference with either five or four workers, likely because spinning interacts with the 4-core quota. It is not retained as a fix.

## Prefetch experiments

All prefetch A/B runs used identical router tracing overhead in control and experimental runs. These are diagnostic harness results, not new authoritative HTTP benchmarks.

| Experiment | Early tokens 0–3, control → test mean wall | Late tokens 8–11, control → test mean wall | Decision |
|---|---:|---:|---|
| Previous top-8, 3 matched pairs | 287.58 → 280.43 ms | **188.98 → 171.79 ms** | Modest late signal; not integrated without a full-cycle win |
| Previous top-16, 2 pairs | 264.94 → 341.03 ms | 169.82 → 167.53 ms | Rejected: unstable early faults and worse late faults/system CPU |
| Previous top-4, 2 pairs | 282.30 → 277.41 ms | 162.12 → 169.95 ms | Rejected: worse late wall time |
| Current router, all 3 projections, 2 pairs | **296.41 → 262.44 ms** | 159.06 → 189.22 ms | Rejected as a general win: cold help but warm regression |
| Current router, down only, 2 pairs | 265.89 → 269.36 ms | 144.98 → 188.21 ms | Rejected |

For previous top-8, late major faults decreased from **2,415 to 2,148** per four tokens and system CPU from **1.434s to 1.275s**. This is a real but modest signal on the repeated prompt, not an 11× opportunity. Diverse prompts reduced previous-top-8 coverage to **37.43%**, so the result should not be generalized without another controlled full-cycle study.

### Random advice is actively harmful

Changing the GGUF mapping from sequential to random file/VMA advice was decisively worse:

- Fresh prompt: **2.78–3.61s → 14.97–18.65s**.
- Prompt major faults: **7,159–10,768 → 913,218–1,165,151**.
- Late four-token mean wall: **165.9–181.4 ms → 994.8–1,212.2 ms**.

Sequential readahead is essential when each selected expert matrix is contiguous. Disabling it turns readahead-assisted faults into massive individual page-fault amplification. The existing sequential behavior remains unchanged.

### Combined router-aware readahead and reclaim

The earlier prefetch-only negative results do not cover the later combined mechanism. The retained OLMoE-only Linux callback issues exact current/previous-router `readahead(2)` requests and reclaims just-used clean file pages with `MADV_DONTNEED` at token completion. Restricting advice to shared, read-only, file-backed host mappings avoids discarding anonymous or repacked data.

Unlike prefetch alone, the combination produced repeatable full-cycle and batch gains with unchanged tested outputs and release PPL. Reclaim-only mode 5 was much weaker (**+3.38%** in the balanced short test) than previous/current readahead plus reclaim mode 2 (**+11.32%**). Long single-sequence HTTP remained inconsistent, so the mechanism is retained as a modest paging optimization rather than presented as a solution to the roofline. Full methods, all cycles, and counterexamples are in [`olmoe_reclaim_readahead.md`](olmoe_reclaim_readahead.md) and [`olmoe_reclaim_readahead_results.json`](olmoe_reclaim_readahead_results.json).

## Router locality and residency bounds

Eight distinct prompts produced **3,824 generation token-layer rows** and **3,696 adjacent rows**. This matters because the older three-cycle Rayleigh trace is token-for-token identical across cycles; static hot-set measurements on that trace only memorize one sequence and are not generalization evidence.

| Experts per layer | Static hot-set, leave-one-prompt-out | LRU | Offline oracle | Oracle − LRU |
|---:|---:|---:|---:|---:|
| 8 | 24.67% | 25.09% | 43.72% | 18.64 points |
| 16 | **43.08%** | **48.77%** | **63.60%** | **14.82 points** |
| 24 | 57.75% | 61.60% | 72.82% | 11.22 points |
| 32 | 69.72% | 70.93% | 77.37% | 6.44 points |

Previous-router coverage on these diverse prompts was **37.43% for top-8**, **52.65% for top-16**, and **69.02% for top-32**.

A static anonymous hot set does not generalize better than LRU, and even a perfect offline replacement policy leaves a modest gap. Large residency caches also consume the same cgroup memory needed for cold pages and compute. These results do not justify building a multi-GB residency engine as an 11× solution.

## Lossless weight representation

Samples of 1,048,576 codes from three real expert tensors found:

| Tensor | Zero fraction | Entropy per code |
|---|---:|---:|
| `blk.0.ffn_gate_exps.weight` | 0.771% | 7.675 bits |
| `blk.7.ffn_up_exps.weight` | 0.748% | 7.686 bits |
| `blk.15.ffn_down_exps.weight` | 0.747% | 7.680 bits |

There is no large lossless sparsity opportunity. Ideal code-only entropy coding saves only a few percent before scales and decompression cost.

### Exact low-rank and shared-base factorization

A subsequent exact-structure probe tested whether dequantized expert matrices or their cross-expert differences could be factorized without changing model math. It covered all 48 projections and found **1,152 nonzero determinants out of 1,152 cases**. Most decisively, all **96 size-1023 cases** were nonzero, proving **rank ≥1023 of a possible 1024** for every sampled individual expert and cross-expert difference.

Useful exact low-rank or shared-base-plus-low-rank factorization is therefore rejected for the tested matrices. The probe used exact binary-rational Q8_0 values and modular determinants; release and ASan/UBSan validation passed. Each projection contributed one individual expert and one difference pair, so this is not a proof about every untested pair or approximate factorization. No inference variant was built. See [`olmoe_exact_rank.md`](olmoe_exact_rank.md) and [`olmoe_exact_rank_results.json`](olmoe_exact_rank_results.json).

### Exact sparse-plus-low-rank remainders

A follow-up tested exact `W = L + S` decompositions by removing largest-magnitude entries into the sparse residual `S` and measuring the rank of `L`. All **672 projection/mode/removal groups** retained **rank ≥129**, even after 90% removal. Zero determinants at extreme removal levels were resolved as singular sampled submatrices: every affected group also had a nonzero size-129 result.

With only 1% residual, the optimistic compute-only ceiling is **5.026× for an individual matrix** or **3.087× with a base shared across eight experts**, already far below the required 25×; larger residuals are worse. Only largest-magnitude masks were tested, so other sparse residuals and approximate decompositions remain separate hypotheses. No inference variant was built. See [`olmoe_sparse_rank.md`](olmoe_sparse_rank.md) and [`olmoe_sparse_rank_results.json`](olmoe_sparse_rank_results.json).

### Exact Kronecker and tensor-product structure

A subsequent probe tested `W = A ⊗ B` and sums of Kronecker products using rearranged-matrix rank proofs. Every divisor factor pair was covered: **8,640 groups and 144,000 cases**, with at least one nonzero determinant in every group. The proven rank bounds limit the best optimistic storage reduction to **20.6869×**, below the required 25× before compute or serving overhead. The single zero minor was resolved by nonzero minors at every eligible size in the same group. Approximate decompositions and other tensor networks remain separate hypotheses. No inference variant was built. See [`olmoe_kronecker_rank.md`](olmoe_kronecker_rank.md) and [`olmoe_kronecker_rank_results.json`](olmoe_kronecker_rank_results.json).

### Direct hybrid compounding test

To test compounding rather than assuming independent speedups, a final exact experiment evaluated `W = K + S` with Kronecker-compressed remainders and largest-magnitude sparse residuals. All **19,200 eligible groups** retained exactly the same rank bound as pure Kronecker; none improved. The best storage bound therefore fell from **20.6869× to 17.1409×** after residual storage was included. Even pure Kronecker multiplied by the strongest measured paging factor gives only **23.5977×**, and that product is an illustration rather than an end-to-end measurement. See [`olmoe_hybrid_rank.md`](olmoe_hybrid_rank.md) and [`olmoe_hybrid_rank_results.json`](olmoe_hybrid_rank_results.json).

## Decode-specific layout prototypes

### Offline-biased SoA Q8_0 kernel

A follow-up prototype moved weight biasing out of the inner loop: weight codes were XOR-biased offline, codes and scales were separated, and activation group sums were precomputed. The exact correction is `raw - 128 * sum4(activation)`. Three versions culminated in eight-block AVX-512 VNNI with vector FP16 scale conversion and permutation-based scale expansion.

Validation covered **34,000 randomized full-range cases** with exact integer results. On the real 17.8 MB projection, v3's maximum stock/SoA difference was **1.79e-7**. Deliberate `-128` tests also exposed overflow in stock's signed-byte pair accumulation; the SoA kernel matched the scalar integer reference rather than reproducing that overflow.

| Version | Median paired SoA/stock time | Best-time SoA/stock ratio | Decision |
|---|---:|---:|---|
| Initial biased SoA | 1.599× | 1.434× | Rejected |
| 16-bit sums + preconverted activation scales | 1.570× | 1.396× | Rejected |
| Eight-block VNNI + vector scale pipeline | **1.082×** | **1.141×** | Rejected; still slower |

The best version narrowed the gap but did not tie stock consistently, so it was not scaled up to a full-model integration. Release and ASan/UBSan differential and real-projection runs passed.

### Expert-major packing and expert-pipelined evaluation

The full active set was also packed into **384 contiguous expert/projection segments** totaling **855,638,016 bytes**. Gate/up/down for each selected expert were adjacent, allowing independent expert-pipelined evaluation with the same stock dot function. Original and packed outputs matched **bitwise** in both run orders.

- Mean cold validation: **0.3671s original versus 0.3699s packed**.
- Mean cold major faults: **8,050.5 original versus 8,008 packed**.
- Warm median packed/original paired ratio: **0.9769** in one order and **1.0132** in the reverse order.

Packing was therefore a performance tie, not a win, and expert-pipelined integration was rejected. The ASan/UBSan packing run also preserved bitwise-identical output.

## Decision

The retained custom engine is a substantial **prompt/batch** improvement, but not a substantial single-token decode improvement. The later router-aware reclaim/readahead mechanism is a real **double-digit full-cycle and batch improvement** in the controlled short, diverse-prompt, and batch suites, while preserving tested outputs and release PPL. It still leaves single-sequence completion far below 100 t/s and does not produce a consistent long-HTTP win. The biased-SoA and expert-major layout prototypes failed their performance acceptance criteria, the exact rank probe rejected useful low-rank/shared-base factorization, the sparse-rank probe rejected largest-magnitude sparse-plus-low-rank decompositions, and the Kronecker probes rejected both standalone and directly compounded hybrid storage paths.

Thus the evidence supports both conclusions: **incremental intact-model improvement was achieved**, and **100 t/s remains unsupported on this host/model configuration**. The measured read and dot floors, fault/reclaim counters, diverse-router bounds, active-byte budget, weight entropy, near-full-rank expert matrices, high-rank sparse remainders, and unchanged hybrid rank bounds all oppose the 100 t/s goal.

Reaching that goal requires changing at least one constraint: fewer bytes moved through lower precision or structured compression with accepted quality loss, fewer active experts/layers, a different model, or hardware with more memory and bandwidth. Those are different tradeoffs and must not be presented as intact-Q8_0 optimizations.

Exact values and raw round summaries are in [`olmoe_memory_graph_results.json`](olmoe_memory_graph_results.json).

## Reproduce the full-working-set ceiling

Use llama.cpp commit `3eb48dc7ea7bfedc76724ce88c37ac02825f268d` and adjust the source/build paths:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf
LLAMA_SRC=/tmp/llama.cpp
LLAMA_BUILD=/tmp/llama.cpp/build

python3 tools/gguf_expert_layout.py "$MODEL" \
  --output /tmp/olmoe-expert-layout.txt --experts 8 --seed 42

g++ -std=c++17 -O3 -march=native -fopenmp -pthread \
  -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/ggml/src" \
  -I"$LLAMA_SRC/ggml/src/ggml-cpu" \
  tools/q8_moe_dot_bench.cpp \
  -L"$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
  -lggml-cpu -lggml-base -lggml -o /tmp/q8-moe-dot-bench

/tmp/q8-moe-dot-bench "$MODEL" /tmp/olmoe-expert-layout.txt \
  5 4 read projection
/tmp/q8-moe-dot-bench "$MODEL" /tmp/olmoe-expert-layout.txt \
  5 4 dot projection
/tmp/q8-moe-dot-bench "$MODEL" /tmp/olmoe-expert-layout.txt \
  5 4 dot stock
```

The layout generator reported **48 projections**, **855,638,016 active bytes**, and **805,306,368 MACs**, and its output matched the tested layout byte-for-byte. Release and ASan/UBSan smoke runs passed. The benchmark performs no model modification and opens the GGUF read-only.
