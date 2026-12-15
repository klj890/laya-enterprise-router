#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/verify_research_development.py --output reports/thesis-experiments/.structural-v3-final-regression-REPLAY.json
PYTHONPATH=src .venv/bin/python scripts/record_thesis_regression.py --input reports/thesis-experiments/.structural-v3-final-regression-REPLAY.json --output reports/thesis-experiments/FINAL-REGRESSION-V3-REPLAY --experiment-id FINAL-REGRESSION-V3-REPLAY
