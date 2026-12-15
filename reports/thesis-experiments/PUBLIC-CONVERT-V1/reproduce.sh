#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py prepare --checkpoint checkpoints/thesis-v4-e1-seed42 --output reports/thesis-experiments/PUBLIC-PREPARED
