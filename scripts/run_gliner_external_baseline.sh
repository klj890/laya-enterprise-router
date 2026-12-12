#!/usr/bin/env bash
# Stage the public baseline in a disposable directory and keep just its summary.
set -euo pipefail
if [[ $# -ne 2 || "$1" != cpu && "$1" != mps ]]; then
  printf 'Usage: %s cpu|mps NEW_EVIDENCE_PATH\n' "$0" >&2
  exit 2
fi
device=$1
output=$2
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -e "$output" ]]; then
  printf 'Expected a new evidence path.\n' >&2
  exit 2
fi
scratch=$(mktemp -d /private/tmp/laya-gliner2-baseline.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$scratch/model/encoder_config" "$scratch/deps"

wheel="$scratch/gliner2-2.2.0-py3-none-any.whl"
curl --proto '=https' --connect-timeout 15 --max-time 30 --fail --silent --show-error \
  'https://files.pythonhosted.org/packages/36/64/bbb96c966669af6ee7bfc9b605a2d8d3065e8b060f0460cfc48bfa829215/gliner2-2.2.0-py3-none-any.whl' \
  --output "$wheel"
printf '%s  %s\n' '649ec00350a2c337640ac980d5dd1b5a44402aaa59cdca9a4619b11f13d9d803' "$wheel" | shasum -a 256 -c -
wheels=("$wheel")
for dependency in requests/2.32.5 urllib3/2.6.3 charset-normalizer/3.4.4; do
  record=$(curl --proto '=https' --connect-timeout 15 --max-time 25 --fail --silent --show-error \
    "https://pypi.org/pypi/$dependency/json" |
    jq -er '.urls[] | select(.filename | endswith("-py3-none-any.whl")) | [.filename,.url,.digests.sha256] | @tsv')
  IFS=$'\t' read -r filename download_url expected_hash <<< "$record"
  [[ "$filename" =~ ^[a-zA-Z0-9_.-]+\.whl$ && "$download_url" == https://files.pythonhosted.org/packages/* ]]
  curl --proto '=https' --connect-timeout 15 --max-time 30 --fail --silent --show-error \
    "$download_url" --output "$scratch/$filename"
  printf '%s  %s\n' "$expected_hash" "$scratch/$filename" | shasum -a 256 -c -
  wheels+=("$scratch/$filename")
done
uv --no-config pip install --python .venv/bin/python --no-cache --no-index --offline --no-deps \
  --target "$scratch/deps" "${wheels[@]}"
export PYTHONPATH="$scratch/deps:$PWD/src" PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1
HF_HUB_OFFLINE=1 .venv/bin/python -c 'from gliner2 import AutoExtractor; assert callable(AutoExtractor.from_pretrained)'

revision=36e46e4c94b7307e8bd59b23b6dfa36519a23269
endpoint="https://huggingface.co/fastino/GLiNER2.5-multi-Decide/resolve/$revision"
for model_file in config.json encoder_config/config.json tokenizer_config.json tokenizer.json; do
  curl --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 90 --max-filesize 17000000 \
    --fail --location --silent --show-error "$endpoint/$model_file" --output "$scratch/model/$model_file"
done

weights="$scratch/model/model.safetensors"
expected_size=1149461028
deadline=$((SECONDS + 2700))
touch "$weights"
for attempt in 1 2 3; do
  before=$(wc -c < "$weights")
  remaining=$((deadline - SECONDS))
  if (( remaining <= 0 )); then
    break
  fi
  printf 'Downloading pinned public weights, attempt %s (%s of %s bytes already received)\n' \
    "$attempt" "$((before))" "$expected_size"
  if curl --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time "$remaining" \
      --speed-limit 16384 --speed-time 180 --max-filesize "$expected_size" --continue-at - \
      --fail --location --silent --show-error "$endpoint/model.safetensors" --output "$weights"; then
    break
  fi
  after=$(wc -c < "$weights")
  if (( after <= before || after >= expected_size )); then
    break
  fi
done
if (( $(wc -c < "$weights") != expected_size )); then
  printf 'Published weight length was not fully downloaded.\n' >&2
  exit 1
fi

HF_HUB_OFFLINE=1 .venv/bin/python scripts/validate_gliner_external_baseline.py \
  --model "$scratch/model" --device "$device" --output "$output"
