#!/usr/bin/env python3
"""Tool-calling agent demo using Qwen2.5-1.5B-Q8_0 on CPU.

Demonstrates agentic coding workflow: read files, run commands, search code.
All inference runs on CPU via llama-server.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, LLAMA_SERVER, RECOMMENDED

SERVER_PORT = 8081
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"

MODEL = RECOMMENDED

# Tool definitions
TOOLS = {
    "read_file": {
        "description": "Read a file from disk",
        "params": ["path"],
    },
    "write_file": {
        "description": "Write content to a file",
        "params": ["path", "content"],
    },
    "run_command": {
        "description": "Execute a shell command",
        "params": ["cmd"],
    },
    "list_directory": {
        "description": "List files in a directory",
        "params": ["path"],
    },
}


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


def complete(prompt: str, n_predict: int = 256) -> str:
    data = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.1,
        "stop": ["\n\n\n", "User:", "```\n\n"],
    }).encode()
    req = urllib.request.Request(
        f"{SERVER_URL}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read()).get("content", "")


def execute_tool(tool_name: str, args: dict) -> str:
    """Execute a tool and return the result."""
    try:
        if tool_name == "read_file":
            path = args.get("path", "")
            return Path(path).read_text()[:2000]  # Limit output
        elif tool_name == "write_file":
            path = args.get("path", "")
            content = args.get("content", "")
            Path(path).write_text(content)
            return f"Wrote {len(content)} bytes to {path}"
        elif tool_name == "run_command":
            cmd = args.get("cmd", "")
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
            return (r.stdout + r.stderr)[:2000]
        elif tool_name == "list_directory":
            path = args.get("path", ".")
            files = list(Path(path).iterdir())
            return "\n".join(str(f) for f in files[:50])
        else:
            return f"Unknown tool: {tool_name}"
    except Exception as e:
        return f"Error: {e}"


def build_system_prompt() -> str:
    tools_desc = "\n".join(
        f"- {name}({', '.join(t['params'])}): {t['description']}"
        for name, t in TOOLS.items()
    )
    return f"""You are a coding agent with access to these tools:
{tools_desc}

To use a tool, respond with JSON: {{"tool": "name", "arguments": {{...}}}}
After receiving a tool result, continue with the next step or provide a final answer.

"""


def run_agent(task: str, max_steps: int = 5):
    """Run the agent loop."""
    print(f"Model: {MODEL.id} ({MODEL.size_mb:.0f} MB, Q8_0)")
    print(f"Task: {task}")
    print("=" * 60)
    
    proc = start_server()
    try:
        system = build_system_prompt()
        context = f"{system}User: {task}\n\nAssistant:"
        
        for step in range(max_steps):
            print(f"\n[Step {step + 1}]", end=" ", flush=True)
            response = complete(context, n_predict=256)
            print(f"LLM: {response[:200]}")
            
            # Try to parse tool call
            import re
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if not json_match:
                print("No tool call detected. Done.")
                break
            
            try:
                tool_call = json.loads(json_match.group())
                tool_name = tool_call.get("tool", "")
                args = tool_call.get("arguments", {})
                
                if tool_name not in TOOLS:
                    print(f"Unknown tool: {tool_name}")
                    break
                
                print(f"  → Calling {tool_name}({args})")
                result = execute_tool(tool_name, args)
                print(f"  ← Result: {result[:200]}")
                
                context += f" {response}\nTool result: {result}\n\nAssistant:"
            except json.JSONDecodeError:
                print("Failed to parse tool call. Done.")
                break
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "List the files in the current directory"
    run_agent(task)
