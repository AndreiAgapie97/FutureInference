# OLMoE exact low-rank factorization probe

## Result

**The exact low-rank/shared-base hypothesis is rejected for the tested OLMoE Q8_0 matrices.** Every sampled individual expert matrix and cross-expert difference has **rank at least 1023 out of a possible 1024**. There is no useful exact low-rank factorization shortcut in these tests, so no inference variant was built and no speedup is claimed.

This was a cheap falsification experiment for the intact-model 100 t/s goal: all 16 layers, all 48 gate/up/down projections, the original Q8_0 weights, and top-8-of-64 routing remain unchanged.

## Hypothesis

An exact factorization could reduce computation without sacrificing quality if either:

1. Each dequantized expert matrix had low rank, allowing `W x` to be evaluated as two smaller products.
2. Experts shared a full-rank base and had low-rank differences, allowing the base to be reused and only small corrections to be streamed.

Either mechanism could reduce MACs and expert-weight traffic. It needed to be tested before building another inference engine.

## Exact rank test

A Q8_0 value is an FP16 scale times a signed int8 code. Both are binary rationals, so each dequantized value can be represented exactly as an integer coefficient times a power of two.

For each deterministic random square submatrix, the probe:

1. Reads the exact FP16 scales and int8 codes.
2. Constructs either one expert matrix or the exact difference between two experts.
3. Scales all entries to integers with a common power of two.
4. Computes the determinant modulo prime **2,147,483,647**.

A nonzero modular determinant proves that the integer determinant is nonzero, hence that the real determinant is nonzero. The full matrix therefore has rank at least the submatrix size. A zero determinant is treated as **inconclusive**, not as proof of low rank.

## Coverage and findings

The run covered all 16 layers and all 48 gate/up/down tensors. Each projection contributed one sampled individual expert and one sampled cross-expert pair. Across the full run, all 64 expert IDs appear somewhere, with 48 distinct individual expert selections and 48 distinct difference pairs.

| Submatrix size | Cases | Nonzero determinants | Resulting rank lower bound |
|---:|---:|---:|---:|
| 33 | 288 | **288** | ≥33 |
| 65 | 288 | **288** | ≥65 |
| 129 | 288 | **288** | ≥129 |
| 257 | 96 | **96** | ≥257 |
| 513 | 96 | **96** | ≥513 |
| 1023 | 96 | **96** | **≥1023** |
| **Total** | **1,152** | **1,152** | — |

There were **576 individual-matrix cases and 576 cross-expert-difference cases**, with **no zero determinants**. Sizes 33–129 used three samples per projection and mode; larger sizes used one.

The tested matrices have at most 1024 rows or columns in their smaller dimension. A rank lower bound of 1023 means each is effectively full rank: rank 1023 or 1024. This rules out every exact factorization of rank 1022 or below for those matrices, including the very low ranks that could have produced a large compute or traffic reduction.

## Validation

- Release and ASan/UBSan self-tests passed for the final checked-in probe.
- **10,000 random 3×3 integer matrices** per self-test run matched exact integer determinants modulo the prime.
- Every finite FP16 bit pattern was checked with codes `-128, -1, 0, 1, 127` against native `_Float16` conversion; **10,000 random exact differences** also matched.
- Synthetic rank-1 and random full-rank Q8_0 tensors each passed **18 release and 18 ASan/UBSan cases** with the expected singular/nonzero behavior.
- The final probe completed **216 real-model ASan/UBSan cases** on layers 0, 7, and 15; every deterministic result matched release.
- The checked-in tools reproduced all **1,152 deterministic real-model results**.
- Development sanitizers caught signed-left-shift undefined behavior, and randomized tests caught missing modular input normalization. Both were fixed before the reported real-model runs.

## Scope and limitations

The rigorous lower bounds apply to the sampled expert matrices and sampled cross-expert pairs, not to every untested pair. Each projection uses one individual expert and one difference pair, although all 48 projections and all 64 expert IDs are covered somewhere in the run.

This does not rule out approximate factorization, nonlinear structure, or a different model representation. Those are separate hypotheses, and approximate factorization would be a quality tradeoff requiring fresh perplexity and output validation.

**No inference benchmark was run because the cheap structure test rejected the hypothesis.** The previous performance numbers are unchanged: balanced short single-sequence completion remains **3.8414 t/s**, diverse-prompt mean completion remains **3.9339 t/s**, and 100 t/s remains unmet. No runtime patch is retained from this experiment.

## Reproduce

Use the OLMoE Q8_0 model with SHA-256 `01b8d6d368bec0bb863bc33d0dc02a7dac5c52138e8ec7f3ce900caa17d30f3b`. From the repository root:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf

python3 tools/q8_rank_layout.py "$MODEL" \
  --output /tmp/q8-rank-layout.txt

g++ -std=c++17 -O3 -Wall -Wextra \
  tools/q8_exact_rank_probe.cpp -o /tmp/q8-exact-rank-probe

/tmp/q8-exact-rank-probe --self-test
/tmp/q8-exact-rank-probe "$MODEL" /tmp/q8-rank-layout.txt \
  > /tmp/q8-rank-results.json
```

The probe requires a compiler with `__int128` and `_Float16` support. It opens the model read-only and does not modify the GGUF. Exact aggregate results and all 96 size-1023 cases are in [`olmoe_exact_rank_results.json`](olmoe_exact_rank_results.json).
