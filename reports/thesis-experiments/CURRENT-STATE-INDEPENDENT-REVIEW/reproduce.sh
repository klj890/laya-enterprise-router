#!/usr/bin/env bash
set -euo pipefail
python -m json.tool progress.json >/dev/null
