#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/build_thesis_v4.py --output /Users/wangtao/claude_project/laya-enterprise-router/data-v4
PYTHONPATH=src .venv/bin/python scripts/audit_thesis_v4.py --data-dir /Users/wangtao/claude_project/laya-enterprise-router/data-v4 --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/V4-DATA-V2/result.json
