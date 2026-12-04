#!/bin/zsh
# Double-click to start LSLM. It opens in your browser; close this window to stop it.
cd "$(dirname "$0")"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
echo "Starting LSLM... (the first start takes about half a minute)"
"$UV" run python run.py
