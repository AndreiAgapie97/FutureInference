#!/usr/bin/env python3

import argparse
import json
import math
from collections import OrderedDict
from pathlib import Path


def lru_hits(requests, capacity):
    cache = OrderedDict()
    hits = 0
    for experts in requests:
        for expert in experts:
            if expert in cache:
                hits += 1
                cache.move_to_end(expert)
            else:
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[expert] = None
    return hits


def oracle_hits(requests, capacity, expert_count):
    infinity = len(requests) + 1
    next_use = [dict() for _ in range(len(requests) + 1)]
    for index in range(len(requests) - 1, -1, -1):
        next_use[index] = next_use[index + 1].copy()
        for expert in set(requests[index]):
            next_use[index][expert] = index
    cache = set()
    hits = 0
    for index, experts in enumerate(requests):
        for expert in experts:
            if expert in cache:
                hits += 1
                continue
            if len(cache) >= capacity:
                evict = max(cache, key=lambda candidate: next_use[index + 1].get(candidate, infinity))
                cache.remove(evict)
            cache.add(expert)
    return hits


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--output", required=True)
    parser.add_argument("--capacities", default="1,2,4,8,16,32")
    args = parser.parse_args()
    capacities = [int(value) for value in args.capacities.split(",")]

    topk = {}
    probs = {}
    expert_count = 64
    with Path(args.trace).open() as handle:
        for line in handle:
            event = json.loads(line)
            if event["phase"] != "generate":
                continue
            key = (event["cycle"], event["layer"], event["token"])
            if event["kind"] == "topk":
                topk[key] = event["data"]
            elif event["kind"] == "probs":
                probs[key] = event["data"]
                expert_count = event["ne"][0]

    sequences = {}
    for (cycle, layer, token), experts in topk.items():
        if (cycle, layer, token) in probs:
            sequences.setdefault((cycle, layer), []).append((token, experts, probs[(cycle, layer, token)]))
    for key in sequences:
        sequences[key].sort(key=lambda item: item[0])

    overlaps = []
    exact_matches = []
    probability_masses = []
    top1_reuse = []
    entropies = []
    top8_masses = []
    max_probs = []
    cache_requests = []
    per_layer = {}
    for (cycle, layer), rows in sequences.items():
        requests = [row[1] for row in rows]
        cache_requests.append(requests)
        layer_overlaps = []
        for index, (_, experts, probabilities) in enumerate(rows):
            entropy = -sum(value * math.log(max(value, 1e-30)) for value in probabilities)
            entropies.append(entropy)
            top8_masses.append(sum(probabilities[expert] for expert in experts))
            max_probs.append(max(probabilities))
            if index == 0:
                continue
            previous_experts = rows[index - 1][1]
            previous_probs = rows[index - 1][2]
            current_set = set(experts)
            previous_set = set(previous_experts)
            overlap = len(current_set & previous_set) / len(experts)
            overlaps.append(overlap)
            layer_overlaps.append(overlap)
            exact_matches.append(float(current_set == previous_set))
            probability_masses.append(sum(previous_probs[expert] for expert in experts))
            top1_reuse.append(float(previous_experts[0] in current_set))
        per_layer[str(layer)] = {"adjacent_overlap": mean(layer_overlaps)}

    total_requests = sum(len(requests) * len(requests[0]) for requests in cache_requests)
    cache = []
    for capacity in capacities:
        lru = sum(lru_hits(requests, capacity) for requests in cache_requests)
        oracle = sum(oracle_hits(requests, capacity, expert_count) for requests in cache_requests)
        cache.append({
            "capacity_per_layer": capacity,
            "lru_hit_rate": lru / total_requests,
            "oracle_hit_rate": oracle / total_requests,
            "oracle_minus_lru": (oracle - lru) / total_requests,
        })

    result = {
        "trace": args.trace,
        "cycles": sorted({key[0] for key in sequences}),
        "layers": len({key[1] for key in sequences}),
        "generation_rows": sum(len(rows) for rows in sequences.values()),
        "token_layer_requests": total_requests,
        "adjacent_overlap": mean(overlaps),
        "exact_set_match_rate": mean(exact_matches),
        "next_expert_probability_mass": mean(probability_masses),
        "current_top1_reuse_rate": mean(top1_reuse),
        "router_entropy_mean": mean(entropies),
        "effective_expert_count_mean": mean([math.exp(value) for value in entropies]),
        "top8_probability_mass_mean": mean(top8_masses),
        "router_max_probability_mean": mean(max_probs),
        "cache": cache,
        "per_layer": per_layer,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
