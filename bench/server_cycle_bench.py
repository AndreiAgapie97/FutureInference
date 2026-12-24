#!/usr/bin/env python3

import argparse
import http.client
import json
import resource
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request_json(connection, port, path, api_key, payload=None):
    headers = {"Authorization": f"Bearer {api_key}"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    connection.request("POST" if payload is not None else "GET", path, body=body, headers=headers)
    response = connection.getresponse()
    data = response.read()
    if response.status != 200:
        raise RuntimeError(f"{path} returned HTTP {response.status}: {data[:500]!r}")
    return json.loads(data) if data else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--server", default="/tmp/llama.cpp/build/bin/llama-server")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt", default="Explain Rayleigh scattering in two sentences.")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--log", default="")
    parser.add_argument("server_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cycles <= 0 or args.warmup < 0 or args.max_tokens <= 0:
        parser.error("cycles and max-tokens must be positive; warmup must be non-negative")

    extra = list(args.server_args)
    if extra and extra[0] == "--":
        extra.pop(0)
    port = free_port()
    output = Path(args.output)
    log_path = Path(args.log) if args.log else output.with_suffix(".server.log")
    results = {
        "model": args.model,
        "server_args": extra,
        "cycles_requested": args.cycles,
        "warmup_requested": args.warmup,
        "max_tokens": args.max_tokens,
        "prompt": args.prompt,
        "system_prompt": args.system_prompt,
        "cache_prompt": False,
        "requests": [],
    }

    with tempfile.TemporaryDirectory(prefix="moe-cycle-") as temp_dir:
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
            "--parallel", "1",
            "--threads-http", "1",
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
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
                try:
                    for cycle in range(-args.warmup, args.cycles):
                        prompt = args.prompt if cycle < 0 else f"{args.prompt}\n\nRequest cycle {cycle}."
                        messages = []
                        if args.system_prompt:
                            messages.append({"role": "system", "content": args.system_prompt})
                        messages.append({"role": "user", "content": prompt})
                        payload = {
                            "messages": messages,
                            "max_tokens": 4 if cycle < 0 else args.max_tokens,
                            "temperature": 0.0,
                            "seed": 42,
                            "stream": False,
                            "cache_prompt": False,
                            "timings_per_token": True,
                        }
                        request_start = time.monotonic()
                        response = request_json(connection, port, "/v1/chat/completions", api_key, payload)
                        wall = time.monotonic() - request_start
                        if cycle < 0:
                            continue
                        usage_data = response.get("usage", {})
                        completion_tokens = usage_data.get("completion_tokens", 0)
                        prompt_tokens = usage_data.get("prompt_tokens", 0)
                        choice = response["choices"][0]
                        content = choice.get("message", {}).get("content", "")
                        timings = response.get("timings", {})
                        record = {
                            "cycle": cycle,
                            "wall_seconds": wall,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "completion_tps": completion_tokens / wall,
                            "total_tps": (prompt_tokens + completion_tokens) / wall,
                            "server_prompt_tps": timings.get("prompt_per_second"),
                            "server_generation_tps": timings.get("predicted_per_second"),
                            "finish_reason": choice.get("finish_reason"),
                            "content": content,
                            "timings": timings,
                        }
                        results["requests"].append(record)
                        print(
                            f"cycle={cycle} prompt={prompt_tokens} generated={completion_tokens} "
                            f"wall={wall:.3f}s completion={record['completion_tps']:.2f}t/s "
                            f"total={record['total_tps']:.2f}t/s server_tg={record['server_generation_tps']}",
                            flush=True,
                        )
                finally:
                    connection.close()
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
