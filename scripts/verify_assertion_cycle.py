"""Hash check of the R63–72 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r63-r72-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r6[3-9]_*.py",
            "scripts/r7[0-2]_*.py",
            "scripts/verify_assertion_cycle.py",
            "tests/test_assertion_cycle.py",
            "docs/plans/r63-r72-assertion.md",
            "docs/plans/r71-cue.md",
            "reports/evidence/r72/*",
            "reports/r01-r72-review.md",
            "reports/r72-tables.md",
            "reports/*r63-r72*.*",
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
