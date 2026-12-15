#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python -m unittest tests.test_weak_overlap -v
