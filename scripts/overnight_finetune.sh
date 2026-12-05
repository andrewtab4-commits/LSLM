#!/usr/bin/env bash
# The night of 2026-12-04 on the Mac, in two parts that need neither Claude nor (for part 2) the internet:
#
#   fetch     wait for LSLM 1 to finish on the rented GPU and copy it back at once (the pod stops itself
#             20 minutes after the end); keeps retrying while the pod answers
#       nohup caffeinate -is bash scripts/overnight_finetune.sh fetch <pod-ip> <ssh-port> >> runs/overnight.log 2>&1 &
#   finetune  fine-tune it here on conflicts + web search and export it for the app; fully offline
#       nohup caffeinate -is bash scripts/overnight_finetune.sh finetune >> runs/overnight.log 2>&1 &
#
# Safe to start again: steps already done are skipped and the fine-tune continues from its checkpoint.
# Mac settings: a short fine-tune (60% of the new examples, each once; ~12.5M tokens, ~7 h on an M4).
set -uo pipefail
cd "$(dirname "$0")/.."
export UV_OFFLINE=1 PYTHONUNBUFFERED=1   # never wait for the network; log lines appear at once
MODE=$1 IP=${2:-} PORT=${3:-}
S() { ssh -i "$HOME/.ssh/runpod_lslm" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 "root@$IP" "$@"; }
stamp() { echo "[$(date +%H:%M)] $*"; }

if [ "$MODE" = fetch ]; then
stamp "1/4 waiting for training to finish on the GPU"
if [ ! -f runs/lslm1/run/final/model.safetensors ]; then
  until S test -f /workspace/run/DONE 2>/dev/null; do
    if S 'grep -q "script ended" /workspace/run_pod.log' 2>/dev/null && ! S test -f /workspace/run/DONE 2>/dev/null; then
      stamp "ERROR: training stopped without finishing; see /workspace/run_pod.log on the pod"; exit 1
    fi
    sleep 60
  done
  stamp "training finished"
fi

stamp "2/4 copying the model and replay data back"
if [ ! -f runs/lslm1/replay/val.bin ] || [ ! -f runs/lslm1/lslm1-Q8_0.gguf ]; then
  # the internet may drop: retry every 30 s for up to 3 hours (the pod itself stops 20 min after the end)
  for i in $(seq 1 360); do
    bash cloud/fetch.sh "$IP" "$PORT" && break
    [ $((i % 10)) -eq 1 ] && stamp "copy failed (no connection or the pod has stopped), retrying"
    sleep 30
  done
fi
for f in runs/lslm1/run/final/model.safetensors runs/lslm1/replay/val.bin runs/lslm1/lslm1-Q8_0.gguf; do
  [ -f "$f" ] || { stamp "ERROR: missing $f: start the pod again in RunPod (Start, not Deploy) and rerun fetch"; exit 1; }
done
stamp "COPIED: $(du -sh runs/lslm1 | cut -f1). The pod can be terminated. Fine-tune waits for your go."
exit 0
fi

[ "$MODE" = finetune ] || { echo "usage: $0 fetch IP PORT | finetune"; exit 2; }
[ -f runs/lslm1/run/final/model.safetensors ] || { stamp "ERROR: the model is not copied yet (run fetch first)"; exit 1; }
stamp "3/4 fine-tuning on this Mac"
D=runs/lslm1-data
mkdir -p "$D"
ln -sf "$PWD/data/v1/ft/tokens/new_train.bin" "$D/new_train.bin"
ln -sf "$PWD/data/v1/ft/tokens/new_val.bin" "$D/new_val.bin"
ln -sfn "$PWD/runs/lslm1/replay" "$D/replay"
if [ ! -f runs/lslm1/model/model.safetensors ]; then
  .venv/bin/python -m v1.finetune train --model runs/lslm1/run/final --data "$D" --out runs/lslm1 \
      --epochs 0.6 --new-frac 0.6 2>&1 | grep --line-buffered -v Warning || { stamp "ERROR: fine-tune failed"; exit 1; }
fi
[ -f runs/lslm1/model/model.safetensors ] || { stamp "ERROR: no fine-tuned model"; exit 1; }

stamp "4/4 exporting for the app"
bash v1/export_gguf.sh runs/lslm1/model runs/lslm1/lslm1-Q8_0.gguf 2>&1 | tail -n 1
stamp "ALL DONE: runs/lslm1/lslm1-Q8_0.gguf and runs/lslm1/lslm1-Q8_0.gguf"
