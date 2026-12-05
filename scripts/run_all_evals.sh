#!/usr/bin/env bash
# Run every comparison (docs/eval-plan.md) on this computer, one model after another, then write the report.
#
#     bash scripts/run_all_evals.sh            # everything (a few hours)
#     QUICK=3 bash scripts/run_all_evals.sh    # the first 3 questions of each set: a check that all runs work
#
# Models whose file is missing are skipped with a note. An interrupted run continues where it stopped
# (delete eval/results/<name>.<mode>.jsonl to redo one). Web mode needs the Tavily key saved in the app.
# Results: eval/report.md (tables), eval/answers.html (every answer side by side).
set -uo pipefail
cd "$(dirname "$0")/.."

LSLM1=${LSLM1:-runs/lslm1/lslm1-Q8_0.gguf}           # LSLM 1 as trained on the GPU
LSLM1_FT=${LSLM1_FT:-runs/lslm1/lslm1-Q8_0.gguf} # after the conflicts + web fine-tune
LIMIT=${QUICK:+--limit $QUICK}

#   name            file                                       extra options
MODELS=(
  "lslm1          $LSLM1                                     --ctx 3072"
  "lslm1       $LSLM1_FT                                  --ctx 3072"
  "lslm-beta      models/granite-4.2-3b-Q4_K_M.gguf          --lora runs/lora-v1.gguf"
  "baguettotron   models/eval/Baguettotron-Q8_0.gguf         --format pleias"
  "bag-600m       models/eval/baguettotron-600m-Q8_0.gguf    --format pleias"
  "lfm3-1.7b      models/eval/LFM3-1.7B-Q8_0.gguf"
)
MODES=${MODES:-closed env web}

for m in "${MODELS[@]}"; do
  read -r name file extra <<< "$m"
  if [ ! -f "$file" ]; then echo "== skip $name: no $file"; continue; fi
  for mode in $MODES; do
    echo "== $name / $mode  ($(date +%H:%M))"
    uv run python scripts/eval_compare.py run --name "$name${QUICK:+-quick}" --model "$file" --mode "$mode" $extra $LIMIT \
      2>&1 | grep -E "^[0-9]+/|results:|Error|error|skipped|needs" | tail -n 3
  done
done
uv run python scripts/eval_compare.py report
