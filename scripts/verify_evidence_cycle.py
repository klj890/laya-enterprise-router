"""Hash check of the R53–62 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r53-r62-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r5[3-9]_*.py",
            "scripts/r6[0-2]_*.py",
            "scripts/verify_evidence_cycle.py",
            "tests/test_evidence_cycle.py",
            "docs/plans/r53-r62-evidence.md",
            "docs/plans/r61-index-audit.md",
            "reports/evidence/r62/*",
            "reports/r01-r62-review.md",
            "reports/r62-tables.md",
            "reports/*r53-r62*.*",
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
