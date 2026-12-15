#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_public_diagnostics.py --data-dir data-public-diagnostics-v2 --device mps --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/PUBLIC-DIAGNOSTICS --model run3=checkpoints/run-3 --model structure=checkpoints/thesis-v4-e2-seed73 --model direct=checkpoints/thesis-v4-e1-seed73
