"""Read-only offline archive check, except when explicitly sealing new results."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "reports/evidence"
MANIFEST = EV / "r41-r46-manifest.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(manifest):
    files = json.loads(manifest.read_text())
    changed = [
        f for f, d in files.items() if not (ROOT / f).is_file() or digest(ROOT / f) != d
    ]
    if changed:
        raise RuntimeError(changed)
    print(manifest.name, len(files), "verified")


def main():
    for f in ("r31-r35-manifest", "r36/manifest", "r37/manifest", "r38-r40-manifest"):
        check(EV / (f + ".json"))
    if sys.argv[1:] == ["--seal"]:
        files = []
        for pattern in (
            "scripts/r4[1-6]_*.py",
            "scripts/*rule*py",
            "tests/test_rule_validity_r46.py",
            "docs/plans/r41*",
            "reports/r41-r46*.md",
            "reports/r46-*.md",
            "reports/mathematical-methods-r41-r46*.tex",
            "reports/evidence/r4[1-6]/*",
        ):
            files.extend(
                p
                for p in ROOT.glob(pattern)
                if p.is_file() and not p.name.startswith(".")
            )
        for filename in (
            "checks.json",
            "quality-audit.json",
            "timing-audit.json",
            "comparisons.json",
            "dispute-bounds.json",
            "latency-summary.json",
            "risk-slices.json",
            "language-replay.json",
        ):
            if EV / "r46" / filename not in files:
                raise RuntimeError(filename)
        with MANIFEST.open("x") as f:
            json.dump(
                {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))},
                f,
                indent=2,
            )
            f.write("\n")
    check(MANIFEST)


if __name__ == "__main__":
    main()
