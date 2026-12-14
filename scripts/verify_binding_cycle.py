"""Hash check of the R123–132 immutable research archive."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest

MANIFEST = EV / "r123-r132-manifest.json"


def main():
    if sys.argv[1:] == ["--seal"]:
        files = set()
        for glob in (
            "scripts/r12[3-9]_*.py",
            "scripts/r13[0-2]_*.py",
            "scripts/verify_binding_cycle.py",
            "tests/test_binding_cycle.py",
            "docs/plans/r123-r132-binding.md",
            "docs/plans/r130-sensitivity.md",
            "docs/plans/r131-source.md",
            "docs/plans/r123-authors.md",
            "reports/evidence/r132/*",
            "reports/r01-r132-review.md",
            "reports/r132-tables.md",
            "reports/*r123-r132*.*",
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
