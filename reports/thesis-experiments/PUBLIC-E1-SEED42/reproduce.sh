#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py score --data-dir reports/thesis-experiments/PUBLIC-CONVERT-V2/prepared --model checkpoints/thesis-v4-e1-seed42 --device mps --output reports/thesis-experiments/.PUBLIC-E1-SEED42-score.json
