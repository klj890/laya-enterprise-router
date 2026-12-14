#!/usr/bin/env bash
# Run in an isolated working directory with P and RUN3 explicitly set.
set -euo pipefail
: "${P:?set P to an existing python with torch}"
: "${RUN3:?set RUN3 to frozen run-3}"
export PYTHONPATH="$PWD/lib:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p evidence
case "$1" in
setup)
    "$P" -m pip install -q --target lib --no-deps laya==0.6.0 vegaml==0.20.8
    "$P" -m pip install -q --target lib 'cryptography>=42'
    "$P" -c 'import torch,laya,vegaml,transformers,sys; print(sys.version,torch.__version__,torch.cuda.get_device_name(),laya.__version__,transformers.__version__); assert laya.__version__=="0.6.0"'
    "$P" -m pip list --format=freeze | sort >evidence/packages.txt
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >evidence/gpu.txt
    "$P" r48_assets.py assets.json
    ;;
run)
    sha256sum -c code.sha256
    for mode in train confirm; do
        for reader in B V; do
            if [[ ! -f evidence/$reader-$mode.json ]]; then
                "$P" -u r48_reader.py "$reader" "$mode" cuda
            fi
            if [[ "$mode" == train ]]; then
                if [[ ! -f evidence/$reader-fit.json ]]; then
                    "$P" -u r49_heads.py "$reader" fit
                fi
                "$P" -u r49_heads.py "$reader" dev lang
            else
                "$P" -u r49_heads.py "$reader" North South
            fi
        done
        if [[ "$mode" == train ]]; then
            sha256sum evidence/*-fit.json code.sha256 >evidence/heads.sha256
            sha256sum -c evidence/heads.sha256
        fi
        tar -czf "$mode-results.tgz" evidence
    done
    "$P" -u r52_latency.py
    tar -czf final-results.tgz evidence
    ;;
*) exit 2;;
esac
