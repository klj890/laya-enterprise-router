#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/freeze_thesis_research_inputs.py --root /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/INPUT-FREEZE-V2-REPLAY
