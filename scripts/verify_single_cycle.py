"""Verify the immutable record and recompute derived metrics offline."""

import json
import sys
from verify_rule_validity import ROOT, EV, check, digest
from r133_input import D, read
from r140_rank import diagnose
from r142_review import review
from r142_history import replay
from r142_tables import render


def verify():
    assert read(D / "review.json") == review()
    assert diagnose() == read(D / "ranking.json")
    h = read(D / "history-check.json")
    assert h["metrics"] == replay(h["raw"])
    assert render() == (ROOT / "reports/r142-tables.md").read_text()
    assert read(D / "checks.json")["successful"]
    print(
        "counts, uncertainty, bias, latency, ranking, fixed-head ablation and tables verified"
    )


if __name__ == "__main__":
    p = EV / "r133-r142-manifest.json"
    verify()
    if sys.argv[1:] == ["--seal"]:
        paths = set()
        for g in (
            "scripts/r13[3-9]_*.py",
            "scripts/r14[0-2]_*.py",
            "scripts/verify_single_cycle.py",
            "tests/test_single_cycle.py",
            "docs/plans/r133-r142-single.md",
            "docs/plans/r140-ranking.md",
            "docs/plans/r142-history-check.md",
            "reports/evidence/r142/*",
            "reports/r01-r142-review.md",
            "reports/r142-tables.md",
            "reports/*r133-r142*.*",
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
