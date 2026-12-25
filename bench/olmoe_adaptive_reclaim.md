# Machine-interface-driven adaptive reclaim

**Status: rejected as a runtime improvement; the existing mode-2 default is unchanged.** This was an opt-in machine/OS experiment, not another matrix decomposition. Two closed-loop policies used live cgroup memory pressure, major-fault, and workingset-refault telemetry. Neither produced a repeatable full-cycle win.

The complete per-request data, normalized ordered pairs, debug counters, and interface snapshots are in [`bench/olmoe_adaptive_reclaim_results.json`](olmoe_adaptive_reclaim_results.json).

## Machine interfaces actually exposed

The checked-in `tools/machine_interface_probe.cpp` uses direct `perf_event_open` and pagemap syscalls rather than relying on unavailable `perf` or `strace` CLIs.

| Interface | Observed result | Consequence |
|---|---|---|
| Hardware cycles, instructions, cache, and stall PMU events | `open_errno=2` (`ENOENT`) for all six probes | No hardware stall-counter-driven scheduler |
| Software page-fault and major-fault events | Available; 8-byte reads succeeded | Usable, but `pid=0` measures only the calling thread, not all workers |
| `perf_event_paranoid` | `2` | Hardware availability cannot be inferred from software-counter success |
| Pagemap | 256/256 pages present and file-shared; **0 nonzero PFNs** | Present/sharing bits work; physical page coloring does not |
| PSI | `/proc/pressure/memory` and `/proc/pressure/cpu` absent | No PSI-dependent controller |
| Cgroup v2 | `memory.current`, `memory.max`, `pgmajfault`, and `workingset_refault_file` readable | Worker-inclusive feedback signal available |
| L3 | **266240K**, 20-way, 212992 sets, 64-byte lines, shared by CPUs `0-4` | Large shared cache, but no PFNs or resctrl for physical partitioning |
| MSR, `/dev/mem`, userfaultfd, resctrl | Absent | No MSR/resctrl/userfaultfd route |

Cgroup counters were therefore used instead of per-thread PMU counters. Counter values in the JSON are snapshots, not stable constants.

## Experimental policies

The base is llama.cpp commit `3eb48dc7ea7bfedc76724ce88c37ac02825f268d`, with the existing Q8 tiled and router-aware reclaim/readahead patches applied first. The experimental patch is [`patches/olmoe-adaptive-reclaim.patch`](../patches/olmoe-adaptive-reclaim.patch), SHA-256:

`d65b78701d8ff9223f74e9b047d3b7bc82abe8a7934a62e5b8d00960f8c0c872`

It passed an independent clean apply and reproduced the tested diff byte-for-byte. Release `llama-server` and `llama-perplexity` builds linked successfully.

### Mode 8: pressure/refault hysteresis

- Same previous+current router `readahead(2)` as mode 2.
- Initially retain pages.
- Reclaim at or above 95% of `memory.max`; stop at or below 85%.
- In the middle band, `refault_delta > 32` stops reclaim; zero refault and major-fault deltas permit it; otherwise retain the previous state.
- If telemetry is unavailable, fall back to mode-2 current-range reclaim.

Only two graph decisions skipped reclaim. Steady-state memory pressure overrode the refault backoff, so this did not exercise a substantially different steady-state policy.

### Mode 9: refault-driven hot/cold reclaim

- Same previous+current router readahead as mode 2.
- At or below 85% of `memory.max`, skip reclaim.
- Above that threshold, `refault_delta > 32` protects the union of current and previous router experts and reclaims only cold complement ranges.
- With low refault deltas, reclaim current ranges as in mode 2.
- If telemetry is unavailable, fall back to mode-2 current-range reclaim.

The debug logs ended with `action=2`, proving that the cold-complement path was exercised. Complement ranges retain the existing shared, read-only, file-backed host-mapping checks and require page-aligned expert strides so page rounding cannot overlap a protected adjacent expert.

The thresholds were initial hypotheses, not tuned or proven constants. No weights, activations, expert selection, or model math changed. All tested HTTP outputs were identical.

## Full-cycle measurements

Method: authenticated **loopback-only** HTTP, complete non-streaming response wall time, temperature 0, seed 42, prompt cache disabled globally and per request. Every run used a fresh server, one warmup, four measured requests, a 28-token prompt, and 16 completion tokens. Thus both fresh prompt processing and generation are included; these are not `llama-bench` TG-only numbers.

Server arguments:

```text
-t 5 -ngl 0 -c 512 -b 512 -ub 512 -lm mmap --no-host --no-repack --poll 50
```

Every pair below is normalized as **test mode / mode 2**, regardless of which ran first. Each mean contains four complete HTTP requests.

| Run order | Mode-2 completion t/s | Test completion t/s | Completion Δ | Mode-2 total t/s | Test total t/s | Total Δ |
|---|---:|---:|---:|---:|---:|---:|
| 2 → 8 | 3.489351 | 3.859523 | +10.6086% | 9.595715 | 10.613688 | +10.6086% |
| 8 → 2 | 3.582067 | 3.535721 | **−1.2938%** | 9.850684 | 9.723234 | **−1.2938%** |
| 2 → 9 | 3.521517 | 3.639794 | +3.3587% | 9.684172 | 10.009433 | +3.3587% |
| 9 → 2 | 3.693162 | 3.766054 | +1.9737% | 10.156196 | 10.356647 | +1.9737% |
| 9 → 2, reverse confirmation | 3.393403 | 3.420035 | +0.7848% | 9.331859 | 9.405097 | +0.7848% |
| 2 → 9, reverse confirmation | 3.686867 | 3.654960 | **−0.8654%** | 10.138883 | 10.051139 | **−0.8654%** |

Pooled results, shown for transparency rather than as proof of a win:

| Experiment | Requests/mode | Mode-2 completion mean | Test completion mean | Pooled Δ | Mode-2 total mean | Test total mean | Pooled total Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mode 8 | 8 | 3.535709 | 3.697622 | +4.5794% | 9.723199 | 10.168461 | +4.5794% |
| Mode 9 | 16 | 3.573737 | 3.620211 | +1.3004% | 9.827778 | 9.955579 | +1.3004% |

Mode 8 had one positive and one negative pair. Mode 9 had three positive pairs and one negative pair across the initial and independent reverse-order confirmation; its pooled difference was only 1.30%, with per-request standard deviations of 0.327 and 0.274 completion t/s for modes 2 and 9. This does not meet the bar for a repeatable runtime improvement.

Debug `reclaim_bytes` values are sums of advised virtual ranges, including repeated advice for the same pages; they are **not** physical storage traffic. Mode 9's larger advised-range sum must not be interpreted as extra SSD I/O.

## Decision and validation scope

Both policies are rejected as replacements for mode 2. The experimental patch is retained only to make the negative result reproducible; it is **not production-ready and not enabled by default**. Final sanitizer and perplexity validation were not run because the policies failed the performance gate. This is not a claim that no adaptive policy could ever help, only that these two measured policies did not establish a win.

The best validated runtime remains the existing mode-2 router-aware readahead/reclaim mechanism. Its previous results are unchanged, and **100 t/s remains unmet**.

## Reproduction

```bash
REPO=/workspace/github__AndreiAgapie97__FutureInference
SRC=/tmp/llama-adaptive-src
BUILD=/tmp/llama-adaptive-build

git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
git -C "$SRC" checkout 3eb48dc7ea7bfedc76724ce88c37ac02825f268d
git -C "$SRC" apply "$REPO/patches/q8-tiled-moe.patch"
git -C "$SRC" apply "$REPO/patches/olmoe-reclaim-readahead.patch"
git -C "$SRC" apply --check "$REPO/patches/olmoe-adaptive-reclaim.patch"
git -C "$SRC" apply "$REPO/patches/olmoe-adaptive-reclaim.patch"

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build "$BUILD" --target llama-server llama-perplexity -j4

g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  "$REPO/tools/machine_interface_probe.cpp" -o /tmp/machine-interface-probe
/tmp/machine-interface-probe /path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf
```

Run the existing cycle benchmark with `LLAMA_MOE_ADVICE=2`, `8`, or `9`, preserving the run orders above:

```bash
LLAMA_MOE_ADVICE=9 LLAMA_MOE_ADVICE_DEBUG=1 \
python3 "$REPO/bench/server_cycle_bench.py" \
  --model /path/to/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf \
  --server "$BUILD/bin/llama-server" \
  --cycles 4 --warmup 1 --max-tokens 16 \
  --prompt 'Explain Rayleigh scattering in two sentences.' \
  --output /tmp/adaptive-m9.json --log /tmp/adaptive-m9.log \
  -- -t 5 -ngl 0 -c 512 -b 512 -ub 512 -lm mmap --no-host --no-repack --poll 50
```
