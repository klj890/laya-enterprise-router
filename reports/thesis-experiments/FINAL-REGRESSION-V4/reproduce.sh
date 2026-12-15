#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/record_thesis_regression.py --input reports/thesis-experiments/.structural-v3-final-regression-REPLAY.json --output reports/thesis-experiments/FINAL-REGRESSION-V4-REPLAY --experiment-id FINAL-REGRESSION-V4-REPLAY
