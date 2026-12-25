# OLMoE router-aware reclaim and readahead

## Result

**Router-aware `readahead(2)` combined with per-token `MADV_DONTNEED` gives a repeatable double-digit improvement in several full-cycle and batch tests. It does not reach 100 t/s.**

Key controlled results on the intact OLMoE Q8_0 top-8-of-64 model are:

- Balanced short HTTP cycles: **9.4898 → 10.5637 total t/s mean**, **+11.32%**; completion throughput **3.4508 → 3.8414 t/s**.
- Four unrelated prompt domains: **10.1241 → 11.5486 total t/s mean**, **+14.07%**; generated outputs matched in every mode-0/mode-2 pair.
- Sixteen sequences, 32 completion tokens each: **26.5836 → 30.8058 aggregate completion t/s**, **+15.88%**.
- Release perplexity remained **2.4445 ± 0.16212** in modes 0, 2, and 5, with identical chunk values to four decimal places.

Single-sequence completion remains far below the 100 t/s goal. Long single-sequence HTTP runs are noisy and do not show a consistent win; all of those runs are retained below rather than replaced by the best cycle.

## Scope and baseline

[`patches/olmoe-reclaim-readahead.patch`](../patches/olmoe-reclaim-readahead.patch) applies independently to llama.cpp commit `3eb48dc7ea7bfedc76724ce88c37ac02825f268d`. It also composes cleanly with [`patches/q8-tiled-moe.patch`](../patches/q8-tiled-moe.patch).

The primary HTTP and batch measurements used **both patches**. In those tests, mode 0 means the custom tiled engine with advice disabled, **not stock llama.cpp**. A separate tiling-disabled harness check isolates the advice mechanism from the tiled kernel.

The optimization is specific to `LLM_ARCH_OLMOE` and Linux file-backed mmap weights. It does not change the GGUF, expert weights, top-8 router selection, activations, or model math. Tiny-MoE was used as an isolation control; this is not a claim of universal support for every Q8 MoE.

## Mechanism

An OLMoE-only evaluation callback observes `ffn_moe_topk-*` router IDs and `result_output`:

1. After each router node, derive the exact gate/up/down expert ranges from the tensor layout.
2. Issue `readahead(2)` for every current router row and, in mode 2, the previous graph's last router row in each layer.
3. At token completion, issue `MADV_DONTNEED` for the just-used clean, shared, read-only file ranges so the cgroup can reclaim them.
4. Chain any existing user evaluation callback.

The model file is **7,359,943,488 bytes**, larger than the **4,236,247,040-byte** cgroup memory limit. Reclaim is therefore intentional: clean file pages can be dropped and faulted back from the same file. This trades later fault/reload work for a smaller resident working set; it is not free memory and is not expected to help every workload.

Only shared, read-only, file-backed host mappings found in `/proc/self/maps` are advised. Anonymous, private, writable, non-host, and repacked (`tensor->extra`) ranges are skipped. The callback is still installed for OLMoE when modes 1–7 are selected even if a particular load configuration has no eligible ranges, so non-mmap/repacked deployments can opt out with mode 0 to avoid callback overhead. Non-Linux stubs are present but were not cross-compiled.

### Modes

`LLAMA_MOE_ADVICE` selects the mode. On Linux, an unset variable defaults to **mode 2**; `LLAMA_MOE_ADVICE=0` opts out.

| Mode | Behavior |
|---:|---|
| 0 | Disabled |
| 1 | Current-router readahead + reclaim |
| 2 | Previous + current router readahead + reclaim; Linux default |
| 3 | Current-router `MADV_WILLNEED` + reclaim |
| 4 | Previous + current `MADV_WILLNEED` + reclaim |
| 5 | Reclaim only |
| 6 | Current-router readahead only |
| 7 | Previous + current readahead only |

Setting `LLAMA_MOE_ADVICE_DEBUG` (presence is sufficient) prints aggregate counters at context destruction. A short final mode-2 run recorded **4,077 readahead calls / 9,101,168,640 bytes**, **2,925 reclaim calls / 6,529,536,000 bytes**, and **0 skipped ranges**. These counters prove that the mechanism issued real OS operations; they are not a performance benchmark by themselves.

## Controlled performance

All primary tests used an authenticated loopback-only server, complete non-streaming HTTP response wall time, temperature 0, seed 42, and prompt caching disabled globally and per request. Common server arguments:

```text
-t 5 -ngl 0 -c 512 -b 512 -ub 512 -lm mmap --no-host --no-repack --poll 50
```

`total t/s` means prompt plus completion tokens divided by complete response wall time. It is not a substitute for completion-only TG.

### Balanced short HTTP, with order reversal

Prompt: `Explain Rayleigh scattering in two sentences.` Each run had one warmup and four measured 16-token completions. Two runs per mode followed the order **0, 2, 5, 5, 2, 0**.

| Mode | Run mean total t/s | Combined total t/s mean ± sample SD | Combined completion t/s mean |
|---:|---:|---:|---:|
| 0 | 9.7247, 9.2549 | 9.4898 ± 0.8677 | 3.4508 |
| 2 | **10.7330, 10.3945** | **10.5637 ± 1.1276** | **3.8414** |
| 5 | 9.8171, 9.8043 | 9.8107 ± 1.1680 | 3.5675 |

Mode 2 is **+11.32%** over mode 0; reclaim-only mode 5 is only **+3.38%**. The individual cycles and run means are in the JSON results.

### Four prompt domains

Two measured cycles per mode and prompt, alternating mode order:

| Prompt | Mode 0 total t/s | Mode 2 total t/s |
|---|---:|---:|
| Parse JSON safely in Python | 9.1627, 9.0004 | 10.7921, 9.1775 |
| Explain TCP congestion control | 9.4969, 8.8815 | 10.4262, 9.8158 |
| Generate a Blender red-cube script | 10.3544, 9.1694 | 12.3190, 10.8629 |
| Review a race-condition example | 12.7426, 12.1847 | 14.9909, 14.0045 |
| **Overall mean** | **10.1241** | **11.5486** |
| **Overall median** | **9.3332** | **10.8275** |

The overall improvement is **+14.07% total t/s** and **+13.87% completion t/s**. Generated outputs were identical between modes for every prompt pair.

### Continuous batching

Each configuration had two runs with one warmup round and two measured rounds per run, reversing mode order between runs.

| Parallel sequences | Completion tokens/sequence | Mode | Aggregate completion t/s mean | Aggregate total t/s mean | Mode-2 gain |
|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 0 | 16.7102 | 45.9530 | — |
| 8 | 16 | 2 | **20.0604** | **55.1661** | **+20.05%** |
| 16 | 16 | 0 | 28.5536 | 78.5224 | — |
| 16 | 16 | 2 | **31.0070** | **85.2693** | **+8.59%** |
| 16 | 32 | 0 | 26.5836 | 49.8443 | — |
| 16 | 32 | 2 | **30.8058** | **57.7609** | **+15.88%** |

These are aggregate throughput numbers across simultaneous requests, not single-sequence TG. Even the best aggregate completion result remains below 100 t/s.

### Long HTTP counterexamples

The checked-in 127-token prompt with 64 completion tokens was also tested. The results are order-dependent and noisy:

| Run | Mode | Total t/s samples | Mean |
|---|---:|---:|---:|
| Initial | 0 | 14.7478, 14.6350 | 14.6914 |
| Initial | 2 | 14.5986, 14.2917 | 14.4452 |
| Initial | 1 | 16.4113, 14.3260 | 15.3687 |
| Repeat | 5 | 14.7729, 15.2393 | 15.0061 |
| Repeat | 2 | **16.7008**, 14.8508 | 15.7758 |
| Repeat | 0 | 13.1990, 13.4310 | 13.3150 |

The initial mode-2 run trailed mode 0, while the later mode-2 run led. The single **16.7008** cycle is not used as acceptance evidence. The balanced short, diverse-prompt, batch, and quality results are the basis for retaining mode 2.

## Quality and correctness

Matched release `llama-perplexity` runs on `bench/agent.py`, three chunks, context 512:

| Mode | Chunk PPL values | Final PPL | Elapsed |
|---:|---|---:|---:|
| 0 | 2.6444, 2.5672, 2.4445 | 2.4445 ± 0.16212 | 15.57s |
| 2 | 2.6444, 2.5672, 2.4445 | **2.4445 ± 0.16212** | 13.88s |
| 5 | 2.6444, 2.5672, 2.4445 | **2.4445 ± 0.16212** | 13.41s |

Additional checks:

- Default mode, explicit mode 2, and debug mode produced the same generated text and compared logit margins; explicit mode 0 was the control.
- With tiled kernels disabled, modes 0 and 2 also produced the same text and compared margins.
- Tiny-MoE modes 0 and 2 produced identical output and margins; the OLMoE-only callback was not instantiated.
- The final release Q8 tiled suite passed **14/14** tests.
- An empty reserve-graph case exposed a `rows == 0` router-indexing bug. The guard was fixed before the final runs.
- Final ASan/UBSan three-chunk perplexity returned 0 with PPL **2.4461 ± 0.16243**.
- Final ASan/UBSan authenticated loopback HTTP smoke returned 0. Sanitizer timings are validation evidence only, not performance claims.
- The independent patch applied cleanly, reproduced the tested diff byte-for-byte, built `llama-server` and `llama-perplexity` without the tiled patch, and passed an authenticated loopback runtime smoke.

These tests do not claim universal bit-identical logits for every input or architecture. They show unchanged model math and matching outputs, compared margins, and release PPL in the tested configurations.

## Why this does not reach 100 t/s

The advice mechanism reduces paging stalls; it does not reduce the active weight traffic or compute:

```text
Active expert-weight bytes = 855,638,016 bytes/token
Active MACs                = 805,306,368 MACs/token
100 t/s requires           = 85.5638016 GB/s of expert-weight traffic alone
100 t/s budget             = 10 ms/token before attention, sampling, detokenization, or HTTP
```

The best newer full-line mapped-bandwidth observation was approximately **69.95 GB/s**, still below the weight-only requirement. Direct-I/O probes achieved only **4.05–4.49 GB/s**. Mode 2 is therefore a useful paging optimization, not a repeal of the roofline. See [`olmoe_memory_graph.md`](olmoe_memory_graph.md) for the deeper memory and graph analysis.

## Build and reproduce

Start with a clean llama.cpp worktree at `3eb48dc7ea7bfedc76724ce88c37ac02825f268d`. From the FutureInference repository root:

```bash
REPO=$PWD
git -C /tmp/llama-moe-advice apply --check \
  "$REPO/patches/q8-tiled-moe.patch" \
  "$REPO/patches/olmoe-reclaim-readahead.patch"
git -C /tmp/llama-moe-advice apply \
  "$REPO/patches/q8-tiled-moe.patch" \
  "$REPO/patches/olmoe-reclaim-readahead.patch"

cmake -S /tmp/llama-moe-advice -B /tmp/llama-moe-advice-build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build /tmp/llama-moe-advice-build -j5 \
  --target llama-server llama-perplexity
```

To use the advice patch without the tiled engine, apply only `olmoe-reclaim-readahead.patch`; its independent build was verified. The patches touch disjoint files and were also checked together with `git apply --check`.

Run a balanced pair from the FutureInference root, changing only the mode and output path:

```bash
MODEL=/path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf
LLAMA_MOE_ADVICE=2 python3 bench/server_cycle_bench.py \
  --model "$MODEL" --server /tmp/llama-moe-advice-build/bin/llama-server \
  --cycles 4 --warmup 1 --max-tokens 16 \
  --prompt 'Explain Rayleigh scattering in two sentences.' \
  --output /tmp/advice-mode2.json -- \
  -t 5 -ngl 0 -c 512 -b 512 -ub 512 \
  -lm mmap --no-host --no-repack --poll 50
```

Use `LLAMA_MOE_ADVICE=0` for the control and reverse run order on the repeat. Run the batch harness similarly with `--parallel 16 --rounds 2 --warmup-rounds 1 --max-tokens 32`.

Exact cycle values, variances, output comparisons, sanitizer results, and limitations are in [`olmoe_reclaim_readahead_results.json`](olmoe_reclaim_readahead_results.json).
