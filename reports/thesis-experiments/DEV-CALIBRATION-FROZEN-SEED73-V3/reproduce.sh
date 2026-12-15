#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_development_calibration.py --checkpoint checkpoints/thesis-v4-e3_frozen-seed73 --data-dir data-v4 --device mps --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/DEV-CALIBRATION-FROZEN-SEED73-V3-REPLAY
