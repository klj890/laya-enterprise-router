"""Assemble a local, allowlisted research snapshot without weights or reserved partitions."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    "README.md", "AGENTS.md", "progress.json", "pyproject.toml", "requirements*.txt", "schema.json", "run.sh",
    "src/enterprise_router/*.py", "tests/*.py", "scripts/*.py", "scripts/*.sh", "docs/**/*.md",
    "schemas/**/*.json", "reports/*.md", "reports/mathematical-methods*.tex",
    "reports/training*.json", "reports/evaluation-protocol-v3.json",
    "reports/e*-v3-seed*-verification.json", "reports/freeze-manifest-v3*.json", "reports/e0-policy-v3.json",
    "reports/dataset-v3-audit.json", "reports/phase0-*.json", "reports/evidence/**/*.json",
    "reports/evidence/e3-mps-rebuild-2026-11-29/*.sha256", "reports/evidence/e3-mps-rebuild-2026-11-29/*remote-sha256.txt",
    "reports/evidence/paired-failure-audit-v1/review.jsonl",
    "reports/evidence/public-screen-v4b-batch8-4b-quality-v1/outcomes.jsonl",
    "reports/evidence/paired-screen-next-v1/run/outcomes.jsonl",
    "reports/evidence/paired-serial-latency-v1/run/outcomes.jsonl",
    "data/candidate-router-v1/public-screen-v1/*.json*", "data/candidate-router-v1/public-screen-v1/sources/**/LICENSE",
    "data/candidate-router-v1/public-screen-v1/sources/ifeval/instruction_following_eval/*.py",
    "data/candidate-router-v1/candidate-target-development-v1/*.json*",
    "data/candidate-router-v1/candidate-target-development-v1/requests/train.jsonl",
    "data/candidate-router-v1/candidate-target-development-v1/requests/validation.jsonl",
    *(f"{directory}/{name}" for directory in ("data-v3", "data-v3-long")
      for name in ("manifest.json", "train.jsonl", "validation.jsonl")),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {p.relative_to(ROOT) for pattern in BASE for p in ROOT.glob(pattern) if p.is_file()}
    hashes = {}
    for path in sorted(paths):
        if (ROOT / path).resolve() != ROOT / path or "__pycache__" in path.parts:
            raise ValueError(f"Unexpected filesystem entry: {path}")
        if path.suffix == ".jsonl" and any(s in path.stem for s in ("calibration", "test", "challenge")):
            raise ValueError(f"Reserved input: {path}")
        hashes[path.as_posix()] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        for name in hashes:
            bundle.write(ROOT / name, name)
        bundle.writestr("SHA256SUMS", "".join(f"{h}  {k}\n" for k, h in hashes.items()))
    with ZipFile(args.output) as bundle:
        if bundle.testzip() or any(hashlib.sha256(bundle.read(k)).hexdigest() != h for k, h in hashes.items()):
            raise ValueError("Archive verification failed")
    print(len(hashes), "entries verified", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
