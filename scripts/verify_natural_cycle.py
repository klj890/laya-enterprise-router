"""Hash check of the R93–102 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r93-r102-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r9[3-9]_*.py",
            "scripts/r10[0-2]_*.py",
            "scripts/verify_natural_cycle.py",
            "tests/test_natural_cycle.py",
            "docs/plans/r93-r102-natural.md",
            "docs/plans/r101-collision.md",
            "reports/evidence/r102/*",
            "reports/r01-r102-review.md",
            "reports/r102-tables.md",
            "reports/*r93-r102*.*",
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
