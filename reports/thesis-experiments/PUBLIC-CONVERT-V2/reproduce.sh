#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src .venv/bin/python scripts/prepare_public_counterfactual_eval.py prepare --checkpoint checkpoints/run-3 --xrag-jsonl data-public-diagnostics-v2/xrag.jsonl --xrag-revision ead86612ac265e578ffee6f838c2180fec6428d9 --ambigqa-jsonl data-public-diagnostics-v2/ambigqa.jsonl --ambigqa-revision e969d0132f4dd28c2939d55be34f1788c00ccfe7 --max-distractor-gap 15 --output reports/thesis-experiments/PUBLIC-PREPARED-V2-REPLAY
