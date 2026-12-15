#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python -m unittest tests.test_thesis_evidence tests.test_thesis_experiment_audit -v
