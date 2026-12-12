#!/usr/bin/env bash
# Development-only mixed short/long update over complete requests.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s E3_CHECKPOINT EMPTY_TEMP_DIRECTORY EMPTY_EVIDENCE_DIRECTORY\n' "$0" >&2
  exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source=$(cd -- "$1" && pwd)
scratch=$(cd -- "$2" && pwd)
evidence=$(cd -- "$3" && pwd)
candidate="$scratch/long-v3-request-weighted-seed73"
for directory in "$scratch" "$evidence"; do
  [[ -z "$(ls -A -- "$directory")" ]] || exit 2
done
cd "$project"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -c 'import torch; assert torch.backends.mps.is_available(); print(torch.__version__)' \
  > "$evidence/torch-version.txt"
shasum -a 256 "$source/model.safetensors" scripts/project_long_training.py scripts/run_long_mixed_candidate.sh \
  src/enterprise_router/train.py src/enterprise_router/runtime.py > "$evidence/run-inputs.sha256"
.venv/bin/python scripts/project_long_training.py --scratch "$scratch/data" --output "$evidence/projection-audit.json"
date -u +%FT%TZ > "$evidence/start-utc.txt"
./run.sh train --base-model "$source" --data-dir "$scratch/data" --output "$candidate" \
  --device mps --candidate-only --seed 73 --epochs 3 --patience 2 --batch-size 4 \
  --max-len 256 --head-max-len 128 --requests-per-step 16 --lr 0.00005 --clip-grad 1.0 \
  > "$scratch/mixed.train.log" 2>&1
.venv/bin/python scripts/verify_e1_candidate.py --source "$source" --candidate "$candidate" \
  --device mps --data-dir "$scratch/data" --output "$evidence/reload-verification.json" \
  > "$scratch/mixed.verify.log" 2>&1
.venv/bin/python -u scripts/validate_short_candidates.py --device mps --models "$source" "$candidate" \
  --output "$evidence/short-validation.json"
.venv/bin/python -u scripts/validate_long_route.py --device mps --model "$candidate" --raw \
  --output "$evidence/long-validation.json"
cp "$candidate/training_metadata.json" "$evidence/candidate-training-metadata.json"
date -u +%FT%TZ > "$evidence/end-utc.txt"
