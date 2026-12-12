"""Run a registered local experiment once, preserving environment, streams, timing and hashes."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from replay_context_studies import ROOT, ENV, now, digest, write


def execute(out, study, program, device):
    plan = ROOT / "docs/plans" / f"2026-12-12-{study}.md"
    if not plan.is_file() or program.parent != ROOT / "scripts" or not program.is_file():
        raise ValueError("Expected an existing plan and project experiment script")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the project virtual environment")
    out.mkdir(parents=True, exist_ok=False)
    target = out / "results.json"
    cmd = [".venv/bin/python", str(program.relative_to(ROOT)), "--device", device,
           "--output", os.path.relpath(target, ROOT)]
    record = dict(study=study, start=now(), command=cmd, cwd="project root", environment=ENV,
                  runner_sha256=digest(Path(__file__)), code_sha256=digest(program), plan_sha256=digest(plan),
                  os=platform.system(), release=platform.release(), arch=platform.machine(),
                  python=platform.python_version(), versions={name: version(name) for name in
                  ("torch", "transformers", "numpy", "laya", "tokenizers")})
    import torch
    record["mps_available"] = torch.backends.mps.is_available()
    write(out / "launch.json", record)
    start = perf_counter()
    try:
        if device == "mps" and not record["mps_available"]:
            raise RuntimeError("MPS not available on this host")
        proc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **ENV}, capture_output=True, text=True)
        record.update(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        print(proc.stdout, end="")
        if proc.returncode:
            print(proc.stderr, file=sys.stderr)
        proc.check_returncode()
        record["result_sha256"] = digest(target)
        if digest(program) != record["code_sha256"] or digest(plan) != record["plan_sha256"]:
            raise ValueError("Plan or implementation changed during execution")
    except Exception as exc:
        record["error"] = str(exc)
        raise
    finally:
        record.update(finish=now(), process_seconds=perf_counter() - start)
        write(out / "run.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=["long-source"])
    parser.add_argument("--device", required=True, choices=["mps", "cpu"])
    parser.add_argument("--output-dir", required=True, type=Path)
    options = parser.parse_args()
    program = ROOT / "scripts" / ("validate_" + options.study.replace("-", "_") + ".py")
    execute(options.output_dir.resolve(), options.study, program, options.device)
