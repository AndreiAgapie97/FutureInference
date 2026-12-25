# OLMoE exact Kronecker-structure probe

## Result

**Exact Kronecker factorization is rejected as a 100 t/s path for the tested OLMoE Q8_0 matrices.** All **8,640 factor groups** have a nonzero rearranged-rank proof. The best optimistic storage reduction anywhere is **20.6869×**, below the required **25×** before compute or serving overhead.

No inference variant was built, no runtime patch was retained, and no speedup is claimed. The model remains the intact 16-layer, top-8-of-64 Q8_0 OLMoE.

## Hypothesis and proof

A Kronecker product `W = A ⊗ B` could store two smaller matrices instead of the full expert matrix. A sum of `r` such products is more general:

```text
W = Σ(t=1..r) A_t ⊗ B_t
```

For `A` with shape `m1 × n1` and `B` with shape `m2 × n2`, define the rearranged matrix:

```text
R[(i,j),(k,l)] = W[i*m2+k, j*n2+l]
```

If `W = A ⊗ B`, then `R` is an outer product and has rank 1. A sum of `r` Kronecker products implies `rank(R) ≤ r`.

The probe evaluates exact binary-rational Q8_0 values and computes determinants modulo **2,147,483,647**. A nonzero minor proves a real rank lower bound. A zero minor is inconclusive and is resolved using other sizes and samples from the same group.

## Coverage

Every divisor pair with both factors at least 2 was tested for both matrix dimensions: **90 factor pairs per projection**. Each projection contributed one individual expert and one cross-expert difference. All 64 expert IDs appear somewhere in the run.

| Minor size | Cases | Nonzero | Zero |
|---:|---:|---:|---:|
| 2 | 25,920 | 25,919 | 1 |
| 3 | 25,920 | **25,920** | 0 |
| 5 | 25,344 | **25,344** | 0 |
| 9 | 24,192 | **24,192** | 0 |
| 17 | 22,464 | **22,464** | 0 |
| 33 | 20,160 | **20,160** | 0 |
| **Total** | **144,000** | **143,999** | **1** |

Every one of the **8,640 groups** has at least one nonzero determinant. The only zero minor belongs to a group with nonzero minors at every eligible size, including 33, so it is a singular sample rather than evidence of Kronecker structure.

## Storage bound

For rearranged dimensions `a × b` and proven rank lower bound `r`, `r` Kronecker terms require at most the following storage fraction compared with the original `a × b` elements:

```text
r * (a + b) / (a * b)
```

Actual rank can only be higher, so the reciprocal is an optimistic storage-speedup upper bound.

| Group rank bound | Groups | Minimum optimistic storage speedup | Maximum optimistic storage speedup |
|---:|---:|---:|---:|
| 3 | 192 | 1.333× | 1.333× |
| 5 | 384 | 1.600× | 1.600× |
| 9 | 576 | 1.778× | 1.778× |
| 17 | 768 | 1.881× | 1.881× |
| 33 | 6,720 | 1.936× | **20.687×** |

The maximum occurs in 1,728 groups; the minimum, **1.333×**, occurs in 192 groups. **Zero groups exceed 25×**, and 3,264 exceed 10×. Representative maximum and minimum groups are recorded in the JSON results.

This is a storage bound, not a measured inference speedup. Compute, factorization construction, indexing, memory movement, attention, sampling, detokenization, and HTTP overhead can only make the practical result worse.

## Validation

- Release and ASan/UBSan self-tests passed, including 10,000 randomized determinant comparisons and exhaustive finite-FP16 conversion checks.
- A planted `A ⊗ B` matrix and a random full-rank control each passed **1,524 release and 1,524 ASan/UBSan cases**. The true factor pair produced zero minors for the planted product; the control produced nonzero minors.
- The final checked-in probe completed **27,000 real-model ASan/UBSan cases** on layers 0, 7, and 15; every deterministic result matched release.
- The checked-in tools reproduced all **144,000 deterministic real-model results**.
- The first real run exposed an exponent-shift edge case for zero coefficients. Zero entries are now emitted as modular zero directly, and all synthetic and real runs were repeated after the fix.

## Scope and limitations

Each projection uses one individual expert and one cross-expert pair, although every factor pair and all 64 expert IDs are covered somewhere. Approximate Kronecker decompositions, other tensor-network forms, and other sparse residuals are separate hypotheses.

**No inference benchmark was run because every factor group’s proven bound is below the required storage reduction.** Balanced short single-sequence completion remains **3.8414 t/s**, diverse-prompt mean completion remains **3.9339 t/s**, and 100 t/s remains unmet.

## Reproduce

Use the OLMoE Q8_0 model with SHA-256 `01b8d6d368bec0bb863bc33d0dc02a7dac5c52138e8ec7f3ce900caa17d30f3b`. From the repository root:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf

python3 tools/q8_rank_layout.py "$MODEL" \
  --output /tmp/q8-rank-layout.txt

g++ -std=c++17 -O3 -Wall -Wextra \
  tools/q8_kronecker_rank_probe.cpp -o /tmp/q8-kronecker-rank-probe

/tmp/q8-kronecker-rank-probe --self-test
/tmp/q8-kronecker-rank-probe "$MODEL" /tmp/q8-rank-layout.txt \
  > /tmp/q8-kronecker-rank-results.json
```

The probe requires a compiler with `__int128` and `_Float16` support. It opens the model read-only and does not modify the GGUF. Aggregate results, rank-bound summaries, and representative storage-bound groups are in [`olmoe_kronecker_rank_results.json`](olmoe_kronecker_rank_results.json).
