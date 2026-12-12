"""Re-run the December context studies offline in a fresh directory, retaining run records."""
import argparse
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"
STUDIES = {
    "context-transfer": "validate_context_transfer",
    "context-controls": "validate_context_controls",
    "context-coverage": "audit_context_coverage",
    "joint-supervision": "validate_joint_supervision",
    "note-control": "validate_note_control",
}
ENV = dict(PYTHONPATH="src", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write("\n")


def compare(reference, replay):
    # Preserve all numerical results, hashes, runtime properties and individual decisions.
    def stable(d):
        return {k: v for k, v in d.items() if k != "timing_seconds"}
    if not reference.get("results") or not replay.get("results"):
        raise ValueError("Empty experiment")
    if stable(reference) != stable(replay):
        keys = [k for k in sorted(set(stable(reference)) | set(stable(replay)))
                if k not in reference or k not in replay or reference[k] != replay[k]]
        raise ValueError(f"Replay diverged in {keys}")
    return sum(len(panel.get("predictions", [])) for arm in replay["results"].values()
               for panel in arm.values() if isinstance(panel, dict))


def run(out, name, script):
    original = EVIDENCE / f"{name}-2026-12-12.json"
    plan = ROOT / f"docs/plans/2026-12-12-{name}.md"
    program = ROOT / f"scripts/{script}.py"
    target = out / f"{name}.json"
    cmd = [".venv/bin/python", f"scripts/{script}.py"]
    if name != "context-coverage":
        cmd += ["--device", "mps"]
    cmd += ["--output", os.path.relpath(target, ROOT)]
    record = dict(study=name, start=now(), command=cmd, cwd="repository root", env=ENV,
                  original_sha256=digest(original), plan_sha256=digest(plan), code_sha256=digest(program))
    start = perf_counter()
    try:
        reference = json.loads(original.read_text())
        if any(record[key] != reference[key] for key in ("plan_sha256", "code_sha256")):
            raise ValueError("Plan or implementation changed since first run")
        process = subprocess.run(cmd, env={**os.environ, **ENV}, cwd=ROOT, text=True, capture_output=True)
        record.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr,
                      process_seconds=perf_counter() - start)
        process.check_returncode()
        replay = json.loads(target.read_text())
        record["replay_sha256"] = digest(target)
        record["verified_prediction_rows"] = compare(reference, replay)
        record["matched_except_timing"] = True
    except Exception as exc:
        record.update(error=str(exc), matched_except_timing=False)
        raise
    finally:
        record["finish"] = now()
        write(out / f"{name}-run.json", record)
    return record["verified_prediction_rows"]


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    context = dict(start=now(), scope="Independent process replay on the same host. Historical inputs and known panels.",
                   os=platform.system(), os_release=platform.release(), macos=platform.mac_ver()[0],
                   arch=platform.machine(), python=platform.python_version(),
                   versions={name: version(name) for name in ("torch", "transformers", "numpy", "laya", "tokenizers")},
                   mps_available=torch.backends.mps.is_available(), runner_sha256=digest(Path(__file__)),
                   sources={p.relative_to(ROOT).as_posix(): digest(p)
                            for pattern in ("scripts/*.py", "src/enterprise_router/*.py", "pyproject.toml",
                                            "data-v3*/train.jsonl", "data-v3*/validation.jsonl")
                            for p in sorted(ROOT.glob(pattern))},
                   environment=ENV)
    write(out / "environment.json", context)
    if not context["mps_available"] or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the project virtual environment on the MPS host")
    counts = {}
    for name, script in STUDIES.items():
        print(now(), "start", name, flush=True)
        counts[name] = run(out, name, script)
        print(now(), "verified", name, counts[name], flush=True)
    write(out / "summary.json", dict(finish=now(), checked_predictions=counts, total=sum(counts.values()),
                                     excludes_only="timing_seconds", environment_sha256=digest(out / "environment.json"),
                                     records={name: digest(out / f"{name}-run.json") for name in counts}))


if __name__ == "__main__":
    main()
