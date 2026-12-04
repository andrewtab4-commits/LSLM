"""Convert a trained LoRA adapter (PEFT folder) to GGUF for llama-server.

    uv run --group train python scripts/export_lora.py runs/lora-v1        # -> runs/lora-v1.gguf

Then set "lora": "runs/lora-v1.gguf" in config.json (or pass it to the eval script).
Needs llama.cpp's source in tools/llama.cpp/src (convert_lora_to_gguf.py and gguf-py).
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
adapter = sys.argv[1].rstrip("/\\")
base = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models", "granite-4.2-3b")
src = os.path.join(ROOT, "tools", "llama.cpp", "src")
env = dict(os.environ, PYTHONPATH=os.path.join(src, "gguf-py"))
out = adapter + ".gguf"
subprocess.run([sys.executable, os.path.join(src, "convert_lora_to_gguf.py"), adapter, "--base", base,
                "--outtype", "f16", "--outfile", out], check=True, env=env)
print("written", out)
