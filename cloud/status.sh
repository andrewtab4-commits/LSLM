#!/usr/bin/env bash
# From the Mac: show training progress on the pod.     bash cloud/status.sh <pod-ip> <ssh-port>
set -euo pipefail
ssh -i "${KEY:-$HOME/.ssh/runpod_lslm}" -p "$2" -o StrictHostKeyChecking=accept-new "root@$1" \
    "cd /workspace/LSLM && bash cloud/run_pod.sh status"
