# Q8 MoE compatibility: second-model test

## Answer

**A second Q8_0 MoE architecture works and benefits substantially, but “any Q8 MoE” is still too broad.** The kernel is operator-level rather than OLMoE-specific; eligibility depends on tensor type, shape, layout, batch size, and CPU features. Per-model numerical quality still needs validation.

## Test model

[`mradermacher/Tiny-Moe-GGUF`](https://huggingface.co/mradermacher/Tiny-Moe-GGUF), revision `d6d8d9b4f317640c8a4ceafa3b14c1fede6045de`:

| Property | Value |
|---|---|
| File | `Tiny-Moe.Q8_0.gguf` |
| Size | 157,343,392 bytes |
| Parameters | 147,886,848 |
| Architecture | `llama` |
| Layers | 12 |
| Embedding / FF length | 768 / 2048 |
| Experts | 2 total, 2 used |
| Expert tensors | Q8_0 `ffn_*_exps` |
| Reduction sizes | 768 and 2048, both divisible by 256 |
| Routing | Top-2-of-2; every expert is active |

This complements OLMoE’s sparse top-8-of-64 routing with a different layer count, expert count, and tensor shape. The tiny merge produces nonsensical greedy text even on stock, so compatibility is judged by relative output and perplexity—not by absolute answer quality.

## Stock versus custom

### Repeated microbenchmark

`llama-bench -p 128 -n 64 -r 5`:

| Build | PP t/s | TG t/s |
|---|---:|---:|
| Stock | 676.04 ± 106.39 | 289.65 ± 24.26 |
| Custom | **1646.01 ± 522.88** | 270.26 ± 49.16 |
| Custom, tiling disabled | 625.54 ± 39.61 | 238.06 ± 12.23 |

Prompt processing is **2.43× stock**. One-row decode remains on stock and is highly variable, so no decode speedup is claimed.

### Full HTTP cycles

Three fresh 62-token prompts with 64 completion tokens:

| Build | Prompt t/s | Completion t/s | Total t/s |
|---|---:|---:|---:|
| Stock | 674.93–734.28 | 175.77–177.66 | 346.05–349.77 |
| Custom | **879.13–1969.82** | 163.00–200.04 | 320.90–393.83 |
| Custom, tiling disabled | 631.89–692.64 | 135.50–175.02 | 266.77–344.56 |

The model is small enough that sub-second variance is substantial. Custom prompt processing was faster in every cycle.

### Output and fallback check

- Patched binary with `GGML_CPU_TILED_MM=0` matched stock output **exactly in all three cycles**.
- Custom tiled output matched stock exactly in cycles 1 and 2.
- Cycle 0 diverged after several greedy tokens, consistent with different floating-point accumulation order. The kernel is not bit-identical.

### Perplexity

Four chunks of `bench/agent.py`, context 512:

| Build | Chunk PPL values | Final PPL | Elapsed |
|---|---|---:|---:|
| Stock | 373.7063, 446.6846, 368.5019, 332.5135 | 332.5135 ± 39.93830 | 3.09s |
| Custom | 371.5845, 446.3292, 368.1572, 332.3707 | **332.3707 ± 39.89986** | **1.14s** |
| Custom, tiling disabled | Identical to stock in every chunk | 332.5135 ± 39.93830 | 3.20s |

The custom pass is **2.71× faster**, with PPL within measured noise. The disabled build reproduces stock PPL exactly, providing a strong fallback control.

## Compatibility checklist

A model can use the optimized path only when its eligible operators have:

1. Actual `GGML_TYPE_Q8_0` weights—not just “Q8” in the filename.
2. A supported CPU dense or `MUL_MAT_ID` operation and compatible tensor layout.
3. F32 destination and F32 or contiguous Q8_0 activations.
4. Reduction size divisible by 256.
5. No repacked `src0->extra` buffer.
6. AVX-512 VNNI, VL, and DQ; other systems use stock.
7. At least two routed rows per MoE expert by default; one-row decode uses stock.

Mixed-quant models can accelerate only eligible Q8_0 operators. Q8_K and other formats use their existing paths.

## Conclusion

The second model confirms that the implementation generalizes beyond OLMoE **when the operator constraints are met**. It does not establish universal support for every Q8 MoE, bit-identical output, or a speedup for single-token decode. Exact measurements are in [`q8_moe_compatibility_results.json`](q8_moe_compatibility_results.json).
