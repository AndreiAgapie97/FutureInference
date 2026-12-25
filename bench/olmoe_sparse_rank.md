# OLMoE exact sparse-plus-low-rank probe

## Result

**Largest-magnitude sparse-plus-low-rank factorization is rejected as a 100 t/s path for the tested OLMoE Q8_0 matrices.** Every tested remainder has **rank at least 129**, even after removing 90% of entries. With only a 1% sparse residual, the optimistic compute-only speedup is at most **5.026×** for an individual matrix or **3.087×** with a base shared across eight experts—far below the required **25×**.

No inference variant was built, no runtime patch was retained, and no speedup is claimed. The model remains the intact 16-layer, top-8-of-64 Q8_0 OLMoE.

## Hypothesis and exact decomposition

A full-rank matrix can still have the exact decomposition:

```text
W = L + S
```

where `S` contains a small set of large-magnitude entries and `L` has low rank. If such a decomposition existed, `S` could be evaluated sparsely and `L` as two smaller products, preserving the original model math.

The probe removes the largest 1%, 5%, 10%, 25%, 50%, 75%, and 90% of entries by value magnitude, with deterministic index tie-breaking. The removed original values form `S`; the remainder is `L`. This is an exact mask, not weight pruning or an approximation.

It then applies the same exact binary-rational modular determinant proof used in [`olmoe_exact_rank.md`](olmoe_exact_rank.md) to random 33×33, 65×65, and 129×129 submatrices of `L`, with three samples per size.

## Coverage and rank results

The run covered all 48 gate/up/down projections across all 16 layers, with one individual expert and one cross-expert difference per projection. All 64 expert IDs appear somewhere in the run.

There are **672 projection/mode/removal groups** and **6,048 determinant cases**. Every group has a nonzero size-129 determinant, so every tested remainder has rank ≥129.

| Removed as sparse residual | Nonzero / 864 cases | Zero determinants | Minimum group rank bound | Optimistic individual speedup | Optimistic shared-base speedup |
|---:|---:|---:|---:|---:|---:|
| 1% | **864** | 0 | ≥129 | **5.026×** | **3.087×** |
| 5% | **864** | 0 | ≥129 | 4.185× | 2.748× |
| 10% | **864** | 0 | ≥129 | 3.461× | 2.416× |
| 25% | **864** | 0 | ≥129 | 2.278× | 1.773× |
| 50% | **864** | 0 | ≥129 | 1.451× | 1.229× |
| 75% | 861 | 3 | ≥129 | 1.065× | 0.940× |
| 90% | 544 | 320 | ≥129 | 0.918× | 0.824× |

### Zero determinants are not low-rank evidence

There are 323 zero determinants: 3 at 75% removal and 320 at 90% removal. They occur in 99 groups, but **every one of those groups also has a nonzero determinant at size 65 or 129**. No group is zero across all sizes and samples.

Thus the zeros are singular sampled submatrices, which are expected for extremely sparse remainders. They are not treated as proof of low rank. The JSON results include every affected group and its resolving nonzero sizes.

## Optimistic compute bound

Every tested projection has 2,097,152 elements and dimensions summing to 3072. A rank-`r` factorization needs approximately `r × 3072` MACs for its two products. At the proven minimum `r = 129`:

```text
Factored-component MAC fraction = 129 * 3072 / 2097152
                                = 0.18896484375
```

For sparse residual fraction `f`, the optimistic individual-matrix MAC fraction is:

```text
f + 0.18896484375
```

For a base evaluation shared across eight experts, it is:

```text
1/8 + f + 0.18896484375
```

These bounds assume one MAC per residual value, ideal factor products, and no cost for masking, indexing, factorization construction, memory traffic, or any other inference work. They are therefore deliberately optimistic upper bounds, not measured performance. Even the best 1% case is far below 25×; larger residuals rapidly eliminate the benefit.

## Validation

- Release and ASan/UBSan self-tests passed, including 10,000 randomized determinant comparisons and exhaustive finite-FP16 conversion checks.
- A synthetic **rank-1 + exactly 1% large-outlier** matrix and a random full-rank control each passed **126 release and 126 ASan/UBSan cases**. Removing 1% exposed the planted rank-1 remainder; the control remained nonsingular.
- The final checked-in probe completed **1,134 real-model ASan/UBSan cases** on layers 0, 7, and 15; every deterministic result matched release.
- The checked-in tools reproduced all **6,048 deterministic real-model results**.

## Scope and limitations

Only largest-magnitude masks were tested. This does not rule out every possible choice of sparse residual or an approximate robust decomposition. Each projection uses one individual expert and one difference pair, although all projections and expert IDs are covered somewhere.

Approximate factorization would be a quality tradeoff requiring fresh perplexity and output validation. It is not presented as an intact-model optimization.

**No inference benchmark was run because the structure probe and compute bounds rejected the route.** Balanced short single-sequence completion remains **3.8414 t/s**, diverse-prompt mean completion remains **3.9339 t/s**, and 100 t/s remains unmet.

## Reproduce

Use the OLMoE Q8_0 model with SHA-256 `01b8d6d368bec0bb863bc33d0dc02a7dac5c52138e8ec7f3ce900caa17d30f3b`. From the repository root:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf

python3 tools/q8_rank_layout.py "$MODEL" \
  --output /tmp/q8-rank-layout.txt

g++ -std=c++17 -O3 -Wall -Wextra \
  tools/q8_sparse_rank_probe.cpp -o /tmp/q8-sparse-rank-probe

/tmp/q8-sparse-rank-probe --self-test
/tmp/q8-sparse-rank-probe "$MODEL" /tmp/q8-rank-layout.txt \
  > /tmp/q8-sparse-rank-results.json
```

The probe requires a compiler with `__int128` and `_Float16` support. It opens the model read-only and does not modify the GGUF. Aggregate results, compute bounds, and all zero-group resolutions are in [`olmoe_sparse_rank_results.json`](olmoe_sparse_rank_results.json).
