#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python -m unittest tests.test_weak_overlap -v && PYTHONPATH=src .venv/bin/python scripts/audit_weak_overlap.py --reference-dir data-retrieval-stress --candidate-dir data-weak-overlap-v2 --output reports/thesis-experiments/WEAK-OVERLAP-DESIGN-AUDIT-V2-REPLAY
