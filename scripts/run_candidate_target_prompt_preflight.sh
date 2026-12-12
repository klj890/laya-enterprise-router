#!/usr/bin/env bash
# Fetch only pinned Qwen tokenizer artifacts and remove them when the audit exits.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  printf 'Usage: %s NEW_OUTPUT_JSON\n' "$0" >&2
  exit 2
fi
case "$1" in
  /*) output=$1 ;;
  *) output="$PWD/$1" ;;
esac
test ! -e "$output"
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
scratch=$(mktemp -d /private/tmp/laya-candidate-tokenizers.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
revision_4b=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
revision_9b=c202236235762e1c871ad0ccb60c8ee5ba337b9a
url_4b="https://huggingface.co/Qwen/Qwen3.5-4B/resolve/$revision_4b"
url_9b="https://huggingface.co/Qwen/Qwen3.5-9B/resolve/$revision_9b"
fetch() {
  curl --disable --location --fail --silent --show-error --connect-timeout 15 --max-time 120 \
    --retry 1 --proto '=https' --proto-redir '=https' "$1" --output "$2"
}
mkdir "$scratch/4b" "$scratch/9b"
for name in config.json tokenizer_config.json chat_template.jinja; do
  fetch "$url_4b/$name" "$scratch/4b/$name"
  fetch "$url_9b/$name" "$scratch/9b/$name"
done
fetch "https://huggingface.co/Qwen/Qwen3.5-9B/raw/$revision_9b/tokenizer.json" "$scratch/9b-tokenizer.pointer"
fetch "$url_4b/tokenizer.json?download=true" "$scratch/4b/tokenizer.json"
read -r tokenizer_sha _ < <(shasum -a 256 "$scratch/4b/tokenizer.json")
rg --quiet --fixed-strings --line-regexp "oid sha256:$tokenizer_sha" "$scratch/9b-tokenizer.pointer"
ln "$scratch/4b/tokenizer.json" "$scratch/9b/tokenizer.json"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/validate_candidate_target_prompt_capacity.py \
  --qwen-4b "$scratch/4b" --qwen-9b "$scratch/9b" --output "$output"
