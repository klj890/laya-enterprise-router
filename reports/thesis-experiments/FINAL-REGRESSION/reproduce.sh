#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/verify_research_development.py --output reports/thesis-experiments/.final-regression.json
