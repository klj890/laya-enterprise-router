#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/audit_weak_overlap.py --reference-dir data-retrieval-stress --candidate-dir data-weak-overlap --output /Users/wangtao/claude_project/laya-enterprise-router/reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V1-REPLAY-REPLAY
