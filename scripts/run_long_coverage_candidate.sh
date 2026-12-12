#!/usr/bin/env bash
# Run a matched E3 update with additional train-only coverage; keep only evidence.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s REBUILT_E3 EMPTY_TEMP_DIRECTORY EMPTY_EVIDENCE_DIRECTORY\n' "$0" >&2
  exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source=$(cd -- "$1" && pwd)
scratch=$(cd -- "$2" && pwd)
evidence=$(cd -- "$3" && pwd)
candidate="$scratch/long-v3-coverage-augmented-seed73"
for directory in "$scratch" "$evidence"; do
  [[ -z "$(ls -A -- "$directory")" ]] || exit 2
done
cd "$project"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
date -u +%FT%TZ > "$evidence/start-utc.txt"
shasum -a 256 "$source/model.safetensors" scripts/{run_long_coverage_candidate.sh,long_training_coverage.py,stage_coverage_training.py,project_long_training.py} \
  src/enterprise_router/{train,runtime,long_route}.py > "$evidence/run-inputs.sha256"
.venv/bin/python scripts/project_long_training.py --scratch "$scratch/data" --output "$evidence/projection-audit.json"
.venv/bin/python scripts/stage_coverage_training.py --data-dir "$scratch/data" --output "$evidence/augmentation-audit.json"
./run.sh train --base-model "$source" --data-dir "$scratch/data" --output "$candidate" \
  --device mps --candidate-only --seed 73 --epochs 3 --patience 2 --batch-size 4 \
  --max-len 256 --head-max-len 128 --requests-per-step 16 --lr 0.00005 --clip-grad 1.0 \
  > "$scratch/coverage.log" 2>&1
cp "$candidate/training_metadata.json" "$evidence/candidate-training-metadata.json"
.venv/bin/python scripts/verify_e1_candidate.py --source "$source" --candidate "$candidate" \
  --device mps --data-dir "$scratch/data" --output "$evidence/reload-verification.json"
.venv/bin/python -u scripts/validate_short_candidates.py --device mps --models "$source" "$candidate" \
  --output "$evidence/short-validation.json"
.venv/bin/python -u scripts/validate_long_route.py --device mps --model "$candidate" --raw \
  --output "$evidence/long-validation.json"
.venv/bin/python -u scripts/validate_long_direct_panel.py --device mps --models "$candidate" \
  --output "$evidence/direct-handling-diagnostic.json"
date -u +%FT%TZ > "$evidence/end-utc.txt"
