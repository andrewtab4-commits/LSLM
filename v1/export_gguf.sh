#!/usr/bin/env bash
# Convert a trained model directory (Hugging Face layout) to GGUF for llama.cpp / the LSLM app.
#     bash v1/export_gguf.sh runs/lslm1/run/final runs/lslm1/lslm1-Q8_0.gguf [q8_0|bf16|f16]
set -euo pipefail
DIR=$(cd "$(dirname "$0")/.." && pwd)
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
cd "$DIR" && "$UV" run --group train python tools/llama.cpp/src/convert_hf_to_gguf.py "$1" --outfile "$2" --outtype "${3:-q8_0}"
