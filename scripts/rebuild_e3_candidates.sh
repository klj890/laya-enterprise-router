#!/usr/bin/env bash
# Rebuild only E1 seed42 and E3 seed73 from the frozen run-3 checkpoint.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  printf 'Usage: %s EMPTY_TEMP_WORK_DIRECTORY EMPTY_EVIDENCE_DIRECTORY\n' "$0" >&2
  exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(cd -- "$1" && pwd)
evidence=$(cd -- "$2" && pwd)
for directory in "$scratch" "$evidence"; do
  if [[ -n "$(ls -A -- "$directory")" ]]; then
    printf 'Refusing to reuse a nonempty directory: %s\n' "$directory" >&2
    exit 2
  fi
done
cd "$project"
export PYTHONPATH="$project/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
{
  date -u +%FT%TZ
  git rev-parse HEAD
  sw_vers
  sysctl -n machdep.cpu.brand_string
  .venv/bin/python -c 'import platform, torch; from importlib.metadata import version; assert torch.backends.mps.is_available(); print(platform.python_version(), torch.__version__, version("laya"), "mps", "fp32")'
} > "$evidence/environment.txt"
{
  printf '%s  %s\n' bcef88d944f676adfe4f53b1d4d570142c36887954466cd3a6bfc94d4bf880d9 checkpoints/run-3/model.safetensors
  printf '%s  %s\n' 61a5af9265186fa785d347811fd531d835bd8b40899ff6629175fe6dd81460ea data-v3/train.jsonl
  printf '%s  %s\n' 7bd6d7fc16d1739474350ba4ff25ec9677179611e1fadb2c2f1fa50ae42f1abb data-v3/validation.jsonl
} > "$evidence/inputs.sha256"
shasum -a 256 -c "$evidence/inputs.sha256"
shasum -a 256 scripts/rebuild_e3_candidates.sh src/enterprise_router/train.py \
  src/enterprise_router/runtime.py scripts/verify_e1_candidate.py scripts/verify_e3_candidate.py \
  schema.json requirements.lock.txt >> "$evidence/inputs.sha256"
train_options=(--data-dir data-v3 --schema schema.json --device mps --candidate-only
  --epochs 12 --patience 3 --batch-size 4 --accumulation 4
  --max-len 256 --head-max-len 128 --lr 0.00005 --clip-grad 1.0)
run_candidate() {
  local label=$1 source=$2 seed=$3 verifier=$4
  shift 4
  local target="$scratch/$label"
  printf 'Training %s at %s\n' "$label" "$(date -u +%FT%TZ)"
  ./run.sh train --base-model "$source" --output "$target" --seed "$seed" \
    "${train_options[@]}" "$@" > "$scratch/$label.train.log" 2>&1
  .venv/bin/python "scripts/$verifier" --source "$source" --candidate "$target" \
    --data-dir data-v3 --device mps --output "$evidence/$label-verification.json" \
    > "$scratch/$label.verify.log" 2>&1
  cp "$target/training_metadata.json" "$evidence/$label-training-metadata.json"
  (cd "$scratch" && shasum -a 256 "$label/model.safetensors") >> "$evidence/checkpoints.sha256"
  printf 'Verified %s at %s\n' "$label" "$(date -u +%FT%TZ)"
}
run_candidate e1-v3-seed42-rebuild checkpoints/run-3 42 verify_e1_candidate.py
run_candidate e3-v3-seed73-rebuild "$scratch/e1-v3-seed42-rebuild" 73 \
  verify_e3_candidate.py --unfreeze-last-encoder-layers 1
date -u +%FT%TZ > "$evidence/end-utc.txt"
