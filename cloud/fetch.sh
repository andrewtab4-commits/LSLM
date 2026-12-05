#!/usr/bin/env bash
# From the Mac: copy the trained model and its logs back, then build the GGUF for the app.
#     bash cloud/fetch.sh <pod-ip> <ssh-port>          -> runs/lslm1/final, runs/lslm1/lslm1-Q8_0.gguf,
#                                                         runs/lslm1/replay (token slices for the fine-tune)
set -euo pipefail
DIR=$(cd "$(dirname "$0")/.." && pwd); OUT=$DIR/runs/lslm1
mkdir -p "$OUT"
ssh -i "${KEY:-$HOME/.ssh/runpod_lslm}" -p "$2" -o StrictHostKeyChecking=accept-new "root@$1" \
    "tar cf - -C /workspace run/final run/predecay run/log.jsonl run/args.json tokens/summary.json" | tar xf - -C "$OUT" --strip-components 0
# replay data for the local fine-tune (so it does not forget): slices of what LSLM 1 was trained on (~270 MB)
mkdir -p "$OUT/replay"
ssh -i "${KEY:-$HOME/.ssh/runpod_lslm}" -p "$2" "root@$1" 'cd /workspace/tokens && mkdir -p /workspace/replay && \
    head -c 100000000 main/train_synth_041.bin > /workspace/replay/synth.bin && \
    head -c 40000000 main/train_fineweb_000_00000.bin > /workspace/replay/fineweb.bin && \
    cp main/val.bin anneal/lslm_0_train.bin /workspace/replay/ && \
    tar cf - -C /workspace replay' | tar xf - -C "$OUT"
bash "$DIR/v1/export_gguf.sh" "$OUT/run/final" "$OUT/lslm1-Q8_0.gguf"
