#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/tests"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p evidence
exec > >(tee evidence/run.log) 2>&1
date -u +%FT%TZ | tee evidence/start-utc.txt
sha256sum -c INPUTS.sha256 | tee evidence/input-integrity.txt
{
  cat /etc/os-release
  uname -srmo
  lscpu
  free -h
  df -h .
  python3 --version
} > evidence/environment.txt
if [[ ! -x bin/uv ]]; then
  curl --proto '=https' --tlsv1.2 -fLsS --retry 3 https://astral.sh/uv/0.11.10/install.sh > evidence/uv-installer.sh
  UV_UNMANAGED_INSTALL="$PWD/bin" sh evidence/uv-installer.sh
fi
bin/uv --version | tee evidence/uv-version.txt
if [[ ! -x .venv/bin/python ]]; then
  bin/uv venv --python /usr/bin/python3 .venv
fi
bin/uv --no-cache pip install --python .venv/bin/python --torch-backend cpu -r requirements.lock.txt
bin/uv pip check --python .venv/bin/python
bin/uv pip freeze --python .venv/bin/python > evidence/packages.freeze.txt
.venv/bin/python -c 'import torch; from importlib.metadata import version; assert torch.__version__.split("+")[0] == "2.11.0" and torch.version.cuda is None and not torch.cuda.is_available(); assert version("laya") == "0.3.21"; print("torch", torch.__version__, "laya", version("laya"), "threads",torch.get_num_threads())' | tee evidence/torch-preflight.txt
.venv/bin/python -m unittest -v test_runtime test_protocol test_policy_v3 \
  test_long_task.LongTaskTests.test_short_unstructured_request_stays_short \
  test_long_task.LongTaskTests.test_numbered_tasks_preserve_spans_constraints_and_dependencies \
  test_long_task.LongTaskTests.test_unsupported_is_explicit_and_never_silently_drops_tasks \
  test_long_task.LongTaskTests.test_unnumbered_constraint_is_preserved_as_shared_context \
  2>&1 | tee evidence/unittest.txt
.venv/bin/python baseline.py cli
.venv/bin/python baseline.py http
.venv/bin/python baseline.py validation
df -h . > evidence/disk-after.txt
date -u +%FT%TZ | tee evidence/end-utc.txt
