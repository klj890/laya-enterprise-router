"""Create a content-addressed Stage-1 dataset freeze manifest."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from enterprise_router.protocol import build_freeze_manifest


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/freeze-manifest-v3-data.json"


def main():
    paths = [
        ROOT / "docs/plans/2026-09-28-rag-routing-precision.md",
        ROOT / "reports/evaluation-protocol-v3.json",
        ROOT / "reports/annotation-v3.md",
        ROOT / "reports/data-v3-card.md",
        ROOT / "reports/dataset-v3-audit.json",
        ROOT / "reports/dataset-v3-audit.md",
        ROOT / "reports/dataset-v3-semantic-review.md",
        ROOT / "src/enterprise_router/dataset_v3.py",
        ROOT / "scripts/audit_dataset_v3.py",
        ROOT / "scripts/freeze_dataset_v3.py",
        ROOT / "tests/test_dataset_v3.py",
    ]
    for directory in (ROOT / "data-v3", ROOT / "data-v3-long"):
        paths.extend(sorted(path for path in directory.iterdir() if path.is_file()))
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Stage-1 freeze inputs missing: {missing}")
    entries = build_freeze_manifest(ROOT, paths, excluded=[OUTPUT])
    payload = {
        "version": 3,
        "stage": 1,
        "status": "frozen",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "synthetic local development data; not production or customer acceptance",
        "self_excluded": str(OUTPUT.relative_to(ROOT)),
        "entries": entries,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "frozen", "output": str(OUTPUT), "entries": len(entries)}))


if __name__ == "__main__":
    main()
