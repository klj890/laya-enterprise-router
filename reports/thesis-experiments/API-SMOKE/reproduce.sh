#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/api_smoke.py --output reports/thesis-experiments/.api-smoke.json
