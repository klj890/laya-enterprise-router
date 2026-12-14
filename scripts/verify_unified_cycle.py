"""Hash check of the R103–112 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r103-r112-manifest.json"


def score_inputs():
    """Validate the data lock without needing the original model files."""
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    for name in ("lock", "design"):
        for key, value in json.loads(
            (EV / "r112" / (name + ".json")).read_text()
        ).items():
            if not key.startswith("checkpoints/") and digest(ROOT / key) != value:
                raise RuntimeError(key)


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r10[3-9]_*.py",
            "scripts/r11[0-2]_*.py",
            "scripts/verify_unified_cycle.py",
            "tests/test_unified_cycle.py",
            "docs/plans/r103-r112-unified.md",
            "docs/plans/r108-format.md",
            "reports/evidence/r112/*",
            "reports/r01-r112-review.md",
            "reports/r112-tables.md",
            "reports/*r103-r112*.*",
        ):
            files.update(
                p for p in ROOT.glob(glob) if p.is_file() and not p.name.startswith(".")
            )
        with MANIFEST.open("x") as f:
            json.dump(
                {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
                f,
                indent=2,
            )
            f.write("\n")
    check(MANIFEST)


if __name__ == "__main__":
    main()
