#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/verify_e3_candidate.py --source checkpoints/thesis-v4-e1-seed73 --candidate checkpoints/thesis-v4-e3_unfrozen-seed17 --data-dir data-v4 --device mps --output reports/thesis-experiments/.unfrozen17-verification-v2.json
