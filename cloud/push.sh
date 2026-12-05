#!/usr/bin/env bash
# From the Mac: copy the training code and LSLM's own conversations to the pod, then start the run there.
#     bash cloud/push.sh <pod-ip> <ssh-port>
# The address and port are in RunPod: pod -> Connect -> "SSH over exposed TCP".
set -euo pipefail
HOST=$1; PORT=$2; KEY=${KEY:-$HOME/.ssh/runpod_lslm}
DIR=$(cd "$(dirname "$0")/.." && pwd)
SSH=(ssh -i "$KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$HOST")
cd "$DIR"
tar czf - --exclude __pycache__ v1 cloud | "${SSH[@]}" "mkdir -p /workspace/LSLM && tar xzf - -C /workspace/LSLM"
"${SSH[@]}" "mkdir -p /workspace/raw/lslm" && cat data/v1/lslm/p*/train.jsonl | "${SSH[@]}" "cat > /workspace/raw/lslm/train.jsonl"
"${SSH[@]}" "cd /workspace/LSLM && PRICE=${PRICE:-3.19} bash cloud/run_pod.sh"
