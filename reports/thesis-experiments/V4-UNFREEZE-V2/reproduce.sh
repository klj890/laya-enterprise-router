#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_unfreeze_comparison.py --source checkpoints/thesis-v4-e1-seed42 --data-dir data-v4 --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/V4-UNFREEZE-V2-REPLAY --device mps
