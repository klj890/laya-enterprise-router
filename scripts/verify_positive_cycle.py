"""Recompute R162 results and verify the sealed research archive."""

import json
import sys
from verify_rule_validity import ROOT, EV, check, digest
from r153_inputs import D, audit, read
from r162_review import review
from r162_tables import render


def main():
    assert audit() == read(D / "lock.json")["info"]
    assert review() == read(D / "review.json")
    assert render() == (ROOT / "reports/r162-tables.md").read_text()
    assert read(D / "checks.json")["successful"]
    p = EV / "r153-r162-manifest.json"
    if sys.argv[1:] == ["--seal"]:
        paths = set()
        for g in (
            "scripts/r15[3-9]_*.py",
            "scripts/r16[0-2]_*.py",
            "scripts/verify_positive_cycle.py",
            "tests/test_positive_cycle.py",
            "docs/plans/r153-r162-positive.md",
            "docs/plans/r153-authors.md",
            "docs/plans/r160-pair-check.md",
            "reports/evidence/r162/*",
            "reports/r01-r162-review.md",
            "reports/r162-tables.md",
            "reports/*r153-r162*.*",
        ):
            paths.update(
                x for x in ROOT.glob(g) if x.is_file() and not x.name.startswith(".")
            )
        with p.open("x") as f:
            json.dump(
                {str(x.relative_to(ROOT)): digest(x) for x in sorted(paths)},
                f,
                indent=2,
            )
            f.write("\n")
    check(p)


if __name__ == "__main__":
    main()
