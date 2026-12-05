#!/usr/bin/env bash
# Download the rival models for the comparison (docs/eval-plan.md) into models/eval. About 3.4 GB in all:
#   Baguettotron-Q8_0.gguf      344 MB  PleIAs/Baguettotron-GGUF (official), Apache 2.0
#   baguettotron-600m           1.2 GB  PleIAs/baguettotron-600m (official weights; no official GGUF)
#                                       -> converted here to baguettotron-600m-Q8_0.gguf (~650 MB), weights deleted
#   LFM3-1.7B-Q8_0.gguf         1.85 GB LiquidAI/LFM3-1.7B-GGUF (official), LFM Open License v1.0 (a rival only)
# Files already there are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
M=models/eval
mkdir -p "$M"
HF=https://huggingface.co

get() {  # repo file dest
    [ -f "$3" ] && { echo "have $3"; return; }
    echo "downloading $2 from $1"
    curl -fL --retry 3 -C - -o "$3.part" "$HF/$1/resolve/main/$2"
    mv "$3.part" "$3"
}

get PleIAs/Baguettotron-GGUF Baguettotron-Q8_0.gguf "$M/Baguettotron-Q8_0.gguf"
get LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q8_0.gguf "$M/LFM3-1.7B-Q8_0.gguf"

if [ ! -f "$M/baguettotron-600m-Q8_0.gguf" ]; then
    W="$M/baguettotron-600m-hf"
    mkdir -p "$W"
    for f in config.json generation_config.json model.safetensors.index.json special_tokens_map.json \
             tokenizer.json tokenizer_config.json model-00001-of-00001.safetensors; do
        get PleIAs/baguettotron-600m "$f" "$W/$f"
    done
    uv run --group train python tools/llama.cpp/src/convert_hf_to_gguf.py "$W" \
        --outfile "$M/baguettotron-600m-Q8_0.gguf" --outtype q8_0
    rm -rf "$W"   # keep the disk clean: only the GGUF is needed
fi
ls -lh "$M"
