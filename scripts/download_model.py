"""Download a base model into models/<name> (weights, config, tokenizer only; no repo code).

    uv run --group train python scripts/download_model.py ibm-granite/granite-4.2-3b
"""
import sys

from huggingface_hub import snapshot_download

repo = sys.argv[1] if len(sys.argv) > 1 else "ibm-granite/granite-4.2-3b"
rev = sys.argv[2] if len(sys.argv) > 2 else None
path = snapshot_download(
    repo, revision=rev, local_dir=f"models/{repo.split('/')[-1]}",
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
)
print("saved to", path)
