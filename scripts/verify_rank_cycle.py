"""Read-only reproduction and SHA verification of R143-152 evidence."""

import sys
import json
from verify_rule_validity import ROOT, EV, check, digest
from r143_data import D, audit, read
from r152_review import review
from r152_tables import render


def main():
    assert audit() == read(D / "lock.json")["info"]
    assert review() == read(D / "review.json")
    assert render() == (ROOT / "reports/r152-tables.md").read_text()
    assert read(D / "checks.json")["successful"]
    p = EV / "r143-r152-manifest.json"
    if sys.argv[1:] == ["--seal"]:
        paths = set()
        for g in (
            "scripts/r14[3-9]_*.py",
            "scripts/r15[0-2]_*.py",
            "scripts/verify_rank_cycle.py",
            "tests/test_rank_cycle.py",
            "docs/plans/r143-r152-ranking.md",
            "docs/plans/r148-solver.md",
            "docs/plans/r150-tail.md",
            "reports/evidence/r152/*",
            "reports/r01-r152-review.md",
            "reports/r152-tables.md",
            "reports/*r143-r152*.*",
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
