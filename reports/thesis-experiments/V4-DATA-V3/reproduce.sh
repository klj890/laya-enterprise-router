#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/build_thesis_v4.py --output /Users/wangtao/claude_project/laya-enterprise-router/data-v4-REPLAY
PYTHONPATH=src .venv/bin/python scripts/audit_thesis_v4.py --data-dir /Users/wangtao/claude_project/laya-enterprise-router/data-v4-REPLAY --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/V4-DATA-V3-REPLAY/result.json
