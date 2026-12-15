#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python -m unittest tests.test_seed_ensemble tests.test_thesis_retrieval_comparison -v
