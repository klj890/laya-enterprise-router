#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_retrieval_stress.py --data-dir data-retrieval-stress --semantic-model /Users/wangtao/.cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e --device mps --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/RETRIEVAL-STRESS-V1-REPLAY
