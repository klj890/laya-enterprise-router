#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_thesis_rag_evaluation.py --data-dir data-thesis-rag --semantic-model /Users/wangtao/.cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e --structure-checkpoint checkpoints/defective-v1/thesis-v4-e2-seed73 --unfreeze-checkpoint checkpoints/defective-v1/thesis-v4-e3_unfrozen-seed42 --device mps --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/RAG-LAZY-SMOKE-REPLAY
