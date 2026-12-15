#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/build_thesis_retrieval_stress.py --output /Users/wangtao/claude_project/laya-enterprise-router/data-retrieval-stress-REPLAY --evidence /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/RETRIEVAL-STRESS-DATA-V1-REPLAY
