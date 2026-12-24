#!/usr/bin/env python3
"""Blender script generator using CPU LLM inference.

Generates Blender Python scripts from natural language descriptions.
Uses Qwen2.5-1.5B-Q8_0 for near-lossless quality on CPU.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, LLAMA_SERVER, RECOMMENDED

SERVER_PORT = 8082
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
MODEL = RECOMMENDED

SYSTEM_PROMPT = """You are a Blender Python expert. Generate complete, runnable Blender scripts.
Use bpy API. Include imports, clear scene setup, and proper object creation.
Only output Python code, no explanations."""


def start_server():
    proc = subprocess.Popen(
        [LLAMA_SERVER, "-m", MODEL.path, "-t", "5", "-ngl", "0",
         "--port", str(SERVER_PORT), "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=1) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("Server failed to start")


def generate_blender_script(description: str, n_predict: int = 1024) -> str:
    prompt = f"{SYSTEM_PROMPT}\n\nCreate a Blender scene: {description}\n\nPython script:"
    data = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.3,
        "stop": ["\n\n\n\n"],
    }).encode()
    req = urllib.request.Request(
        f"{SERVER_URL}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        result = json.loads(r.read())
        content = result.get("content", "")
        timings = result.get("timings", {})
        tg_tps = timings.get("predicted_per_second", 0)
        print(f"  (Generated at {tg_tps:.1f} tokens/sec)", file=sys.stderr)
        return content


def main():
    description = sys.argv[1] if len(sys.argv) > 1 else \
        "a cube, a sphere, and a cone arranged in a triangle, with a sun light and camera"
    
    print(f"Model: {MODEL.id} ({MODEL.size_mb:.0f} MB)")
    print(f"Description: {description}")
    print("=" * 60)
    
    proc = start_server()
    try:
        script = generate_blender_script(description)
        
        # Extract code from markdown block if present
        import re
        code_match = re.search(r"```(?:python)?\n(.*?)```", script, re.DOTALL)
        code = code_match.group(1) if code_match else script
        
        print("\n" + code)
        
        # Save to file
        out_path = Path(__file__).parent / "generated_scene.py"
        out_path.write_text(code)
        print(f"\nSaved to {out_path}")
        print(f"Run with: blender --background --python {out_path}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
