#!/usr/bin/env bash
# Run one long-only development candidate while keeping weights in temporary storage.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  printf 'Usage: %s NEW_EVIDENCE_DIRECTORY\n' "$0" >&2
  exit 2
fi
mkdir -- "$1"
evidence=$(cd -- "$1" && pwd)
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -c 'import torch; assert torch.backends.mps.is_available(); print(torch.__version__)' > "$evidence/torch-version.txt"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/laya-long-only.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
candidate="$scratch/long-only-seed73"
source=checkpoints/run-3
shasum -a 256 "$source/model.safetensors" scripts/{run_long_only_candidate.sh,stage_long_only_training.py,context_pair_training.py,long_training_coverage.py,project_long_training.py} \
  src/enterprise_router/{train,runtime,long_route,long_task}.py > "$evidence/run-inputs.sha256"
.venv/bin/python scripts/stage_long_only_training.py --scratch "$scratch/data" --output "$evidence/staging-audit.json"
date -u +%FT%TZ > "$evidence/start-utc.txt"
printf 'Training temporary candidate in %s\n' "$scratch"
if ! ./run.sh train --base-model "$source" --data-dir "$scratch/data" --output "$candidate" \
  --device mps --candidate-only --seed 73 --epochs 3 --patience 2 --batch-size 4 \
  --max-len 256 --head-max-len 128 --requests-per-step 16 --lr 0.00005 --clip-grad 1.0 \
  > "$scratch/train.log" 2>&1; then
  tail -12 "$scratch/train.log" >&2
  exit 1
fi
cp "$candidate/training_metadata.json" "$evidence/training-metadata.json"
.venv/bin/python scripts/verify_e1_candidate.py --source "$source" --candidate "$candidate" \
  --device mps --data-dir "$scratch/data" --output "$evidence/reload-verification.json"
.venv/bin/python scripts/validate_long_route.py --device mps --model "$candidate" --raw --batch-sizes 8 \
  --output "$evidence/long-validation.json"
.venv/bin/python scripts/validate_long_direct_panel.py --device mps --models "$candidate" \
  --output "$evidence/direct-handling-diagnostic.json"
for panel in original fresh; do
  .venv/bin/python scripts/validate_native_context_pairs.py --device mps --panel "$panel" "$candidate" \
    > "$evidence/${panel}-context-diagnostic.json"
done
.venv/bin/python scripts/audit_long_fallback_capacity.py --input long-only "$evidence/long-validation.json" \
  --output "$evidence/fallback-capacity.json"
date -u +%FT%TZ > "$evidence/end-utc.txt"
