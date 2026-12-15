#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_unfreeze_comparison.py --source checkpoints/thesis-v4-e1-seed73 --data-dir data-v4 --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/V4-UNFREEZE-V3-REPLAY --device mps --checkpoint-root checkpoints/v4-unfreeze-v3-REPLAY
