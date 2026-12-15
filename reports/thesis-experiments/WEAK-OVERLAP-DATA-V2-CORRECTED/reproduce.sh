#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/build_thesis_weak_overlap.py --output /Users/wangtao/claude_project/laya-enterprise-router/data-weak-overlap-v2-REPLAY --evidence /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/WEAK-OVERLAP-DATA-V2-CORRECTED-REPLAY --cross-answer-language chinese --version v2
