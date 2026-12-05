#!/usr/bin/env bash
# One-off for the night of 2026-12-04: as soon as LSLM 1 finishes on the pod, use the ~20 minutes before the pod
# stops itself (already paid for), right after the model is copied, to run the bf16-vs-FP8 test for LSLM 2 (v1/fp8_test.py), and copy the results
# to runs/fp8_test.jsonl. Independent of the model copy (scripts/overnight_finetune.sh fetch) and of Claude.
#     nohup bash cloud/fp8_after_done.sh <pod-ip> <ssh-port> >> runs/fp8_test.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
S() { ssh -i "$HOME/.ssh/runpod_lslm" -p "$2" -o BatchMode=yes -o ConnectTimeout=20 "root@$1" "${@:3}"; }
stamp() { echo "[$(date +%H:%M)] $*"; }
stamp "waiting for LSLM 1 to finish and to be copied to this Mac (the model comes first)"
until S "$1" "$2" test -f /workspace/run/DONE 2>/dev/null; do sleep 30; done
# the copy (scripts/overnight_finetune.sh fetch) brings run/final, run/predecay and replay/; wait for all of them
until [ -f runs/lslm1/run/final/model.safetensors ] && [ -f runs/lslm1/run/predecay/model.safetensors ] \
      && [ -f runs/lslm1/replay/lslm_0_train.bin ]; do sleep 10; done
sleep 20   # let the copy finish writing its last file
stamp "model copied; starting the FP8 test on the pod"
S "$1" "$2" 'cd /workspace/LSLM && nohup python -m v1.fp8_test --data /workspace/tokens/main --out /workspace/fp8_test.jsonl > /workspace/fp8_test.log 2>&1 &'
misses=0
while [ $misses -lt 10 ]; do   # until the summary is in, or the pod has been unreachable for ~5 minutes
  sleep 30
  if out=$(S "$1" "$2" 'cat /workspace/fp8_test.jsonl 2>/dev/null' 2>/dev/null); then
    misses=0
    [ -n "$out" ] && printf '%s\n' "$out" > runs/fp8_test.jsonl
    echo "$out" | grep -q '"summary"' && { stamp "FP8 TEST DONE"; cat runs/fp8_test.jsonl; exit 0; }
    echo "$out" | grep -c '"mode"' | xargs -I{} echo "[$(date +%H:%M)] modes finished: {}"
  else
    misses=$((misses+1))
  fi
done
stamp "pod no longer answers; partial results (if any) are in runs/fp8_test.jsonl"
