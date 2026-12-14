"""Hash check of the R113–122 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r113-r122-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r11[3-9]_*.py",
            "scripts/r12[0-2]_*.py",
            "scripts/verify_event_cycle.py",
            "tests/test_event_cycle.py",
            "docs/plans/r113-r122-events.md",
            "docs/plans/r120-target.md",
            "docs/plans/r113-authors.md",
            "reports/evidence/r122/*",
            "reports/r01-r122-review.md",
            "reports/r122-tables.md",
            "reports/*r113-r122*.*",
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
