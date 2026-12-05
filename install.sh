#!/bin/sh
# LSLM installer for macOS and Linux:  ./install.sh   (add --yes to skip the questions)
set -e
cd "$(dirname "$0")"
UV="$(command -v uv || true)"
[ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ] && UV="$HOME/.local/bin/uv"
if [ -z "$UV" ]; then
  echo "LSLM needs uv, a small tool that sets up Python for it (https://docs.astral.sh/uv/)."
  case " $* " in
    *" --yes "*) ;;
    *) printf "Install uv now? [Y/n] "; read -r a; case "$a" in [nN]*) echo "Install uv, then run ./install.sh again."; exit 1;; esac ;;
  esac
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
exec "$UV" run python scripts/install.py "$@"
