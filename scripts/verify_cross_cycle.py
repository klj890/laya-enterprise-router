"""Hash check of the R73–82 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r73-r82-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r7[3-9]_*.py",
            "scripts/r8[0-2]_*.py",
            "scripts/verify_cross_cycle.py",
            "tests/test_cross_cycle.py",
            "docs/plans/r73-r82-cross.md",
            "docs/plans/r81-*.md",
            "reports/evidence/r82/*",
            "reports/r01-r82-review.md",
            "reports/r82-tables.md",
            "reports/*r73-r82*.*",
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
