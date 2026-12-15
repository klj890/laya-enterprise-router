#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/run_thesis_history_baseline.py --data-dir data-v4 --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/HISTORY-SURFACE-BASELINE-V1-REPLAY
