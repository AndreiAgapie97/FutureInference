# OLMoE hybrid Kronecker + sparse-residual probe

## Result

**The combined hypothesis was tested directly, and it did not compound.** All **19,200 eligible hybrid groups** retained exactly the same rearranged-rank bound as their pure-Kronecker counterparts. The best optimistic storage reduction therefore **fell from 20.6869× to 17.1409×** when sparse-residual storage was included.

No inference variant was built, no runtime patch was retained, and no speedup is claimed. The model remains the intact 16-layer, top-8-of-64 Q8_0 OLMoE.

## Why a hybrid test is necessary

Rejecting each standalone route does not prove that a combination cannot work. However, speedups can be multiplied only when they affect independent costs. Multiple factorizations of the same expert weights generally overlap, so their storage fractions must be analyzed together rather than multiplied.

This probe tests the exact hybrid:

```text
W = K + S
```

where `S` contains largest-magnitude entries removed into a sparse residual and `K` is the remainder evaluated for Kronecker structure.

For rearranged dimensions `a × b`, sparse fraction `f`, and proven rearranged-rank lower bound `r`, the optimistic storage fraction is:

```text
f + r * (a + b) / (a * b)
```

The fractions **add**. A 5% residual already caps storage speedup at 20× even if the remainder were free; at 4%, the cap is 25× before storing any remainder.

## Necessary filter and coverage

Only groups satisfying this condition could exceed 25× even with rank 1:

```text
f + (a + b) / (a * b) < 0.04
```

Consequently, only 1%, 2%, and 3% residuals required testing. Skipped groups are already at or below 25× by construction.

The run covered all 48 projections, one individual expert and one cross-expert difference per projection, every eligible divisor factor pair, and minor sizes 2, 3, 5, 9, 17, and 33 with three samples each.

| Residual | Eligible groups | Skipped groups | Cases | Nonzero | Zero | Best optimistic hybrid speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 6,720 | 1,920 | 120,960 | 120,944 | 16 | **17.1409×** |
| 2% | 6,720 | 1,920 | 120,960 | 120,916 | 44 | **14.6328×** |
| 3% | 5,760 | 2,880 | 103,680 | 103,591 | 89 | **12.7649×** |
| **Total** | **19,200** | **6,720** | **345,600** | **345,451** | **149** | — |

Each residual has 1,728 groups tied at its best bound. No eligible group exceeds 25×.

## Direct pure-versus-hybrid comparison

Every hybrid group was matched to the same projection, expert selection, and factor pair in the pure-Kronecker run:

| Rank-bound comparison | Groups |
|---|---:|
| Same bound | **19,200** |
| Lower bound after masking | **0** |
| Higher bound after masking | **0** |

Thus masking did not make any eligible remainder easier to compress by this measure. The sparse residual only added storage, reducing the best bound from **20.6869× pure Kronecker to 17.1409× hybrid**.

### What about multiplying by the paging win?

The strongest measured diverse-prompt paging/reclaim factor is **1.1407×**. Mechanical multiplication gives:

- Pure Kronecker bound × paging: **23.5977×**
- Hybrid bound × paging: **19.5528×**

Both remain below 25×. These products are arithmetic illustrations, **not end-to-end measurements**. The earlier 5.026× sparse-factorization figure applies to the same weight remainder and must not be multiplied into the Kronecker bound either.

## Zero determinants

There are 149 zero minors in 149 groups: 148 at size 2 and one at size 3. **Every affected group has a nonzero size-33 minor**, and every eligible group has rank bound 33. The zeros are singular samples, not evidence of a low-rank hybrid remainder. All affected groups and their resolving sizes are included in the JSON results.

## Validation

- Release and ASan/UBSan self-tests passed, including 10,000 randomized determinant comparisons and exhaustive finite-FP16 conversion checks.
- A planted **Kronecker + exactly 1% outliers** matrix and a random control each passed **2,772 release and 2,772 ASan/UBSan cases**. Masking exposed the planted rank-1 remainder; every control size had a nonzero minor.
- The final checked-in probe completed **64,800 real-model ASan/UBSan cases** on layers 0, 7, and 15; every deterministic result matched release.
- The checked-in tools reproduced all **345,600 deterministic real-model results**.

## Scope and limitations

Only largest-magnitude residuals capable of passing the 25× necessary filter were tested. Other sparse masks and approximate decompositions remain separate hypotheses. Each projection uses one individual expert and one difference pair, although all projections and expert IDs are covered somewhere.

**No inference benchmark was run because the direct hybrid bound decreased rather than increased.** Balanced short single-sequence completion remains **3.8414 t/s**, diverse-prompt mean completion remains **3.9339 t/s**, and 100 t/s remains unmet.

## Reproduce

Use the OLMoE Q8_0 model with SHA-256 `01b8d6d368bec0bb863bc33d0dc02a7dac5c52138e8ec7f3ce900caa17d30f3b`. From the repository root:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf

python3 tools/q8_rank_layout.py "$MODEL" \
  --output /tmp/q8-rank-layout.txt

g++ -std=c++17 -O3 -Wall -Wextra \
  tools/q8_hybrid_rank_probe.cpp -o /tmp/q8-hybrid-rank-probe

/tmp/q8-hybrid-rank-probe --self-test
/tmp/q8-hybrid-rank-probe "$MODEL" /tmp/q8-rank-layout.txt \
  > /tmp/q8-hybrid-rank-results.json
```

The probe requires a compiler with `__int128` and `_Float16` support. It opens the model read-only and does not modify the GGUF. Aggregate results, pure-versus-hybrid comparisons, and all zero-group resolutions are in [`olmoe_hybrid_rank_results.json`](olmoe_hybrid_rank_results.json).
