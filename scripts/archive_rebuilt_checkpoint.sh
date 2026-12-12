#!/usr/bin/env bash
# Stream a candidate delta to the existing GCE evidence host, without a local archive.
set -euo pipefail
if [[ $# -ne 5 ]]; then
  printf 'Usage: %s ZONE INSTANCE PROJECT CANDIDATE_DIRECTORY EVIDENCE_FILE\n' "$0" >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
zone=$1
instance=$2
cloud_project=$3
candidate=$4
evidence=$5
label=$(basename -- "$candidate")
case "$label" in
  e1-v3-seed42-rebuild|e3-v3-seed73-rebuild|long-v3-request-weighted-seed73|long-v3-coverage-augmented-seed73) ;;
  *) printf 'Unexpected rebuild name: %s\n' "$label" >&2; exit 2 ;;
esac
if [[ -e "$evidence" ]]; then
  printf 'Refusing to replace evidence: %s\n' "$evidence" >&2
  exit 2
fi
expected=$(shasum -a 256 "$candidate/model.safetensors" | awk '{print $1}')
transfer_sha=$(shasum -a 256 scripts/transfer_checkpoint.py | awk '{print $1}')
result=$(
  .venv/bin/python scripts/transfer_checkpoint.py pack checkpoints/run-3 "$candidate" |
    gcloud compute ssh --zone "$zone" "$instance" --project "$cloud_project" --quiet \
      --ssh-flag='-o BatchMode=yes' --ssh-flag='-o ConnectTimeout=10' \
      --ssh-flag='-o ServerAliveInterval=20' --command="
        set -eu
        umask 077
        cd \"\$HOME/laya-router-validation/gce-cpu-baseline-2026-11-29\"
        printf '%s  %s\\n' '$transfer_sha' checkpoint-transfer-2026-11-29.py | sha256sum -c - >&2
        capsule=\$(mktemp -d \"\$PWD/.capsule.XXXXXX\")
        trap 'rm -rf -- \"\$capsule\"' EXIT
        tar -xzf - -C \"\$capsule\"
        python3 checkpoint-transfer-2026-11-29.py restore checkpoints/run-3 'checkpoints/$label' \"\$capsule\"
      " -- -T
)
if [[ "$result" != "$expected checkpoints/$label" ]]; then
  printf 'Remote checksum acknowledgement differs: %s\n' "$result" >&2
  exit 1
fi
printf '%s\n' "$result" > "$evidence"
printf '%s\n' "$result"
