"""Capture a secret-free GPU environment snapshot and run a small CUDA smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args: str) -> str | None:
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    manifest = workspace / "data/candidate-router-v1/manifest.json"
    available = torch.cuda.is_available()
    devices = []
    for index in range(torch.cuda.device_count() if available else 0):
        properties = torch.cuda.get_device_properties(index)
        devices.append({
            "index": index,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        })

    smoke = {"status": "not_run"}
    if available:
        torch.manual_seed(20260929)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        left = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        right = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        product = left @ right
        torch.cuda.synchronize()
        smoke = {
            "status": "passed" if torch.isfinite(product).all().item() else "failed",
            "operation": "2048x2048_fp16_matmul",
            "wall_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    snapshot = {
        "schema_version": 1,
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": available,
        "cuda_device_count": torch.cuda.device_count(),
        "devices": devices,
        "cuda_smoke": smoke,
        "nvidia_smi": command(
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ),
        "git_head": command("git", "-C", str(workspace), "rev-parse", "HEAD"),
        "dataset_manifest_sha256": sha256(manifest) if manifest.exists() else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(snapshot, ensure_ascii=False))
    if not available or smoke["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
