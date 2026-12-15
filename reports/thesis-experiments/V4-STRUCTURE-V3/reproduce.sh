#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_structure_comparison.py --data-dir data-v4 --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/V4-STRUCTURE-V3-REPLAY --device mps --base-model checkpoints/run-3 --checkpoint-root checkpoints/v4-structure-v3-REPLAY --seeds 42,17,73
