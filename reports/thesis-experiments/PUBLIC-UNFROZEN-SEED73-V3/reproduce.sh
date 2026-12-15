#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_public_diagnostics.py --data-dir data-public-diagnostics-v2 --device mps --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/PUBLIC-UNFROZEN-SEED73-V3-REPLAY --model unfrozen=checkpoints/thesis-v4-e3_unfrozen-seed73
