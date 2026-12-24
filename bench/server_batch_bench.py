#!/usr/bin/env python3

import argparse
import concurrent.futures
import http.client
import json
import resource
import secrets
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from server_cycle_bench import free_port, request_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--server", default="/tmp/llama.cpp/build/bin/llama-server")
    parser.add_argument("--parallel", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt", default="Explain Rayleigh scattering in two sentences.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--log", default="")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.parallel <= 0 or args.rounds <= 0 or args.warmup_rounds < 0 or args.max_tokens <= 0:
        parser.error("parallel, rounds, and max-tokens must be positive; warmup-rounds must be non-negative")

    extra = list(args.server_args)
    if extra and extra[0] == "--":
        extra.pop(0)
    port = free_port()
    output = Path(args.output)
    log_path = Path(args.log) if args.log else output.with_suffix(".server.log")
    results = {
        "model": args.model,
        "server_args": extra,
        "parallel": args.parallel,
        "rounds_requested": args.rounds,
        "warmup_rounds_requested": args.warmup_rounds,
        "max_tokens": args.max_tokens,
        "prompt": args.prompt,
        "cache_prompt": False,
        "rounds": [],
        "requests": [],
    }

    with tempfile.TemporaryDirectory(prefix="moe-batch-") as temp_dir:
        key_path = Path(temp_dir) / "api-key"
        api_key = secrets.token_urlsafe(32)
        key_path.write_text(api_key + "\n")
        key_path.chmod(0o600)
        command = [
            args.server,
            "-m", args.model,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key-file", str(key_path),
            "--parallel", str(args.parallel),
            "--cont-batching",
            "--threads-http", str(args.parallel),
            "--no-cache-prompt",
            *extra,
        ]
        start = time.monotonic()
        with log_path.open("w") as log:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited with {proc.returncode}; see {log_path}")
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/health",
                            headers={"Authorization": f"Bearer {api_key}"},
                        )
                        with urllib.request.urlopen(req, timeout=1) as response:
                            if response.status == 200:
                                break
                    except Exception:
                        if time.monotonic() - start > 300:
                            raise RuntimeError(f"server readiness timeout; see {log_path}")
                        time.sleep(0.1)
                results["ready_seconds"] = time.monotonic() - start

                def execute(index, max_tokens):
                    prompt = f"{args.prompt}\n\nRequest cycle {index}."
                    payload = {
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "seed": 42,
                        "stream": False,
                        "cache_prompt": False,
                        "timings_per_token": True,
                    }
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
                    try:
                        request_start = time.monotonic()
                        response = request_json(connection, port, "/v1/chat/completions", api_key, payload)
                        wall = time.monotonic() - request_start
                    finally:
                        connection.close()
                    usage = response.get("usage", {})
                    choice = response["choices"][0]
                    return {
                        "index": index,
                        "wall_seconds": wall,
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "finish_reason": choice.get("finish_reason"),
                        "content": choice.get("message", {}).get("content", ""),
                        "timings": response.get("timings", {}),
                    }

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
                    for round_index in range(-args.warmup_rounds, args.rounds):
                        max_tokens = 4 if round_index < 0 else args.max_tokens
                        indices = [
                            (round_index + args.warmup_rounds) * args.parallel + worker
                            for worker in range(args.parallel)
                        ]
                        round_start = time.monotonic()
                        futures = [pool.submit(execute, index, max_tokens) for index in indices]
                        records = [future.result() for future in futures]
                        wall = time.monotonic() - round_start
                        if round_index < 0:
                            continue
                        prompt_tokens = sum(record["prompt_tokens"] for record in records)
                        completion_tokens = sum(record["completion_tokens"] for record in records)
                        round_result = {
                            "round": round_index,
                            "wall_seconds": wall,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "completion_tps": completion_tokens / wall,
                            "total_tps": (prompt_tokens + completion_tokens) / wall,
                            "requests": records,
                        }
                        results["rounds"].append(round_result)
                        results["requests"].extend(records)
                        print(
                            f"round={round_index} parallel={args.parallel} prompt={prompt_tokens} "
                            f"generated={completion_tokens} wall={wall:.3f}s "
                            f"completion={round_result['completion_tps']:.2f}t/s "
                            f"total={round_result['total_tps']:.2f}t/s",
                            flush=True,
                        )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                results["server_returncode"] = proc.returncode
                results["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                results["server_log"] = str(log_path)

    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"RESULTS={output}")


if __name__ == "__main__":
    main()
