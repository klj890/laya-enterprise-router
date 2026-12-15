#!/usr/bin/env bash
set -euo pipefail
HTTPS_PROXY=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 PYTHONPATH=src .venv/bin/python scripts/fetch_thesis_public_sources.py --output data-public-diagnostics-v2-REPLAY --limit 100
