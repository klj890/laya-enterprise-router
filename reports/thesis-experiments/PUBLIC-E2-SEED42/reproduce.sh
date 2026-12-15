#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py score --data-dir reports/thesis-experiments/PUBLIC-CONVERT-V2/prepared --predictions reports/thesis-experiments/.PUBLIC-E2-SEED42-predictions.jsonl --output reports/thesis-experiments/.PUBLIC-E2-SEED42-score.json
