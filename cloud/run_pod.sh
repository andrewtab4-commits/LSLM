#!/usr/bin/env bash
# LSLM 1 training run on one rented GPU (RunPod, H100 NVL). Run on the pod from the copied project folder:
#     bash cloud/run_pod.sh            # download data -> tokenize -> train (in the background, survives SSH drops)
#     bash cloud/run_pod.sh status     # progress: last log line, ETA, cost so far
# Everything lives in /workspace (the pod's volume). Steps already done are skipped on a rerun,
# and training continues from its last checkpoint.
# Safety: the pod stops itself (GPU billing ends) 20 min (STOP_AFTER_MIN) after the script ends for any reason
# (touch /workspace/KEEP to prevent that), and training itself stops after --max-hours. Copy the model to the Mac before that (cloud/fetch.sh).
set -euo pipefail

W=${W:-/workspace}
CODE=$(cd "$(dirname "$0")/.." && pwd)
PRICE=${PRICE:-6.57}            # $/hour of the GPU(s), for the cost estimate (3x A100 SXM)
GPUS=${GPUS:-3}                 # number of GPUs for DDP (1 = single-GPU path)
SYNTH_FILES=${SYNTH_FILES:-95}  # 95 x ~107M tokens after filtering ~= 10B tokens (40 tok/param for 250M)
FINEWEB_TOKENS=${FINEWEB_TOKENS:-5e8}
TOKENS=${TOKENS:-10e9}
CONTRADICTIONS=${CONTRADICTIONS:-200000}  # stage 1: contradictory fact pairs ("minus times minus")
RAW=$W/raw; TOK=$W/tokens; RUN=$W/run
HF=https://huggingface.co/datasets

if [ "${1:-}" = "status" ]; then
    tail -n 1 "$RUN/log.jsonl" 2>/dev/null || echo "no training log yet"
    tail -n 3 "$W/run_pod.log" 2>/dev/null
    [ -f "$RUN/DONE" ] && echo "DONE: $(cat "$RUN/DONE")"
    exit 0
fi

if [ -z "${LSLM_BG:-}" ]; then           # re-run ourselves in the background, logging to a file
    LSLM_BG=1 nohup bash "$0" "$@" > "$W/run_pod.log" 2>&1 &
    echo "started in the background; log: $W/run_pod.log   progress: bash cloud/run_pod.sh status"
    exit 0
fi

stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
# an SSH session does not see the pod's own variables; runpodctl (self-stop) needs them
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -r /proc/1/environ ]; then
    while IFS= read -r -d '' kv; do
        case "$kv" in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv";; esac
    done < /proc/1/environ
fi
on_exit() {   # whatever happens (finished, failed), the GPU must not stay rented for long
    stamp "script ended (code $?). The pod stops in ${STOP_AFTER_MIN:-20} min unless $W/KEEP exists."
    sleep $(( ${STOP_AFTER_MIN:-20} * 60 ))
    [ -f "$W/KEEP" ] && { stamp "KEEP found, not stopping"; return; }
    runpodctl stop pod "$RUNPOD_POD_ID" || stamp "could not stop the pod: stop it in the RunPod console"
}
trap on_exit EXIT
cd "$CODE"

stamp "1/4 python packages"
python - <<'EOF' || pip install --quiet --break-system-packages "torch>=2.5"
import torch; v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); assert v >= (2, 5), v
EOF
pip install --quiet --break-system-packages sentencepiece pyarrow numpy jinja2 safetensors torchao
python -c "import torch; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"

stamp "2/4 download data"
mkdir -p "$RAW/synth" "$RAW/fineweb" "$RAW/tools" "$RAW/lslm"
fetch() {   # url dest sha256
    [ -f "$2" ] && return 0
    curl -sSL --fail --retry 5 -C - -o "$2.part" "$1"
    if [ -n "$3" ] && [ "$(sha256sum "$2.part" | cut -d' ' -f1)" != "$3" ]; then
        echo "checksum mismatch: $2"; rm -f "$2.part"; return 1
    fi
    mv "$2.part" "$2"
}
export -f fetch
python - "$SYNTH_FILES" > "$RAW/list.tsv" <<'EOF'
import json, sys, urllib.request
n = int(sys.argv[1])
def tree(repo, path=""):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive=true"
    return json.load(urllib.request.urlopen(url))
synth = sorted((x for x in tree("PleIAs/SYNTH") if x["path"].endswith(".parquet")), key=lambda x: x["path"])[:n]
for x in synth:
    print(f"https://huggingface.co/datasets/PleIAs/SYNTH/resolve/main/{x['path']}\tsynth/{x['path']}\t{x['lfs']['oid']}")
fw = sorted((x for x in tree("HuggingFaceFW/fineweb-edu", "sample/10BT") if x["path"].endswith(".parquet")),
            key=lambda x: x["path"])[:1]
for x in fw:
    print(f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/{x['path']}\tfineweb/{x['path'].split('/')[-1]}\t{x['lfs']['oid']}")
tc = [x for x in tree("stindardlogic/tool-calling-english-100k") if x["path"].endswith(".jsonl")]
for x in tc:
    print(f"https://huggingface.co/datasets/stindardlogic/tool-calling-english-100k/resolve/main/{x['path']}\ttools/{x['path']}\t{x['lfs']['oid']}")
EOF
echo "$(wc -l < "$RAW/list.tsv") files to fetch"
(cd "$RAW" && awk -F'\t' '{print $1" "$2" "$3}' list.tsv | xargs -P 8 -n 3 bash -c 'fetch "$0" "$1" "$2"')
ls "$RAW/lslm"/*.jsonl > /dev/null 2>&1 || { echo "missing $RAW/lslm/*.jsonl (copied from the Mac by cloud/push.sh)"; exit 1; }
du -sh "$RAW"

stamp "3/4 tokenize"
if [ ! -f "$TOK/summary.json" ]; then
    SP_THREADS=1 python -m v1.prepare --workers "${WORKERS:-14}" --out "$TOK" --synth "$RAW"/synth/*.parquet --fineweb "$RAW"/fineweb/*.parquet \
        --fineweb-tokens "$FINEWEB_TOKENS" --tools "$RAW"/tools/*.jsonl --lslm "$RAW"/lslm/*.jsonl --contradictions "$CONTRADICTIONS"
fi
du -sh "$TOK"

stamp "4/4 train"
# DDP on N GPUs (set GPUS=8 for a multi-GPU pod; 1 keeps the single-GPU path).
GPUS=${GPUS:-1}
if [ "$GPUS" -gt 1 ]; then
    torchrun --nproc_per_node="$GPUS" -m v1.train --preset lslm1-250m --data "$TOK/main" --anneal "$TOK/anneal" --anneal-weight 0.08 \
        --out "$RUN" --tokens "$TOKENS" --price "$PRICE" --max-hours "${MAX_HOURS:-12}" --ddp --opt-dtype bf16 --fp8 2>&1 | grep -v "Warning"
else
    python -m v1.train --preset lslm1-250m --data "$TOK/main" --anneal "$TOK/anneal" --anneal-weight 0.08 \
        --out "$RUN" --tokens "$TOKENS" --price "$PRICE" --max-hours "${MAX_HOURS:-12}" --opt-dtype bf16 --fp8 2>&1 | grep -v "Warning"
fi
stamp "training finished"
