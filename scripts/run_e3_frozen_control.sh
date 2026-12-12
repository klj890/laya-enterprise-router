#!/usr/bin/env bash
# One preregistered frozen-continuation control matched to a verified E3 run.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  printf 'Usage: %s REBUILD_TEMP_DIRECTORY REBUILD_EVIDENCE_DIRECTORY\n' "$0" >&2
  exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(cd -- "$1" && pwd)
evidence=$(cd -- "$2" && pwd)
cd "$project"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source="$scratch/e1-v3-seed42-rebuild"
control="$scratch/e3-seed73-frozen-control"
test -s "$evidence/e3-v3-seed73-rebuild-verification.json"
test ! -e "$control"
steps=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["optimizer_steps"])' \
  "$evidence/e3-v3-seed73-rebuild-training-metadata.json")
shasum -a 256 -c "$evidence/inputs.sha256"
[[ "$steps" =~ ^[1-9][0-9]*$ ]]
./run.sh train --base-model "$source" --output "$control" --data-dir data-v3 \
  --schema schema.json --device mps --candidate-only --seed 73 --batch-size 4 \
  --accumulation 4 --max-len 256 --head-max-len 128 --lr 0.00005 --clip-grad 1.0 \
  --epochs 12 --patience 13 --max-steps "$steps" > "$scratch/e3-frozen-control.train.log" 2>&1
.venv/bin/python scripts/verify_e1_candidate.py --source "$source" --candidate "$control" \
  --device mps --data-dir data-v3 --output "$evidence/frozen-control-verification.json" \
  > "$scratch/e3-frozen-control.verify.log" 2>&1
.venv/bin/python scripts/validate_short_candidates.py --device mps --models \
  "$control" "$scratch/e3-v3-seed73-rebuild" --output "$evidence/frozen-control-comparison.json"
cp "$control/training_metadata.json" "$evidence/frozen-control-training-metadata.json"
