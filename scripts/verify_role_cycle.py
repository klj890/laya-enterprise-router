"""Hash check of the R83–92 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r83-r92-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r8[3-9]_*.py",
            "scripts/r9[0-2]_*.py",
            "scripts/verify_role_cycle.py",
            "tests/test_role_cycle.py",
            "docs/plans/r83-r92-role.md",
            "docs/plans/r91-lexical.md",
            "reports/evidence/r92/*",
            "reports/r01-r92-review.md",
            "reports/r92-tables.md",
            "reports/*r83-r92*.*",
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
