#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py prepare --checkpoint checkpoints/run-3 --output reports/thesis-experiments/.PUBLIC-RUN3-prepared && PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py score --data-dir reports/thesis-experiments/.PUBLIC-RUN3-prepared --model checkpoints/run-3 --device mps --output reports/thesis-experiments/.PUBLIC-RUN3-score.json
