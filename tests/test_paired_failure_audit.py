"""CPU-only checks for the immutable public-screen failure review bundle."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from enterprise_router.paired_failure_audit import build_bundle, load_bundle, write_bundle


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
NINE = ROOT / "reports/evidence/paired-screen-next-v1/run"
V5B = ROOT / "reports/evidence/public-screen-v5b-batch8-9b-feasibility-v1"


class PairedFailureAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary, cls.rows = build_bundle(DATASET, FOUR, NINE, V5B)

    def test_fixed_joint_failures_and_pending_human_boundary(self) -> None:
        self.assertEqual(len(self.rows), 39)
        self.assertEqual(self.summary["oracle_pass_count"], 81)
        self.assertFalse(self.summary["quality_gate_passed"])
        self.assertEqual(self.summary["reviewed_count"], 0)
        self.assertEqual(self.summary["failure_pairs"], {
            "strict_mismatch/strict_mismatch": 20,
            "truncation/strict_mismatch": 1,
            "truncation/truncation": 18,
        })
        self.assertTrue(all(row["review_status"] == "pending_human"
                            and row["review_category"] is None
                            and row["review_note"] is None for row in self.rows))
        self.assertEqual(len({row["family_id"] for row in self.rows}), 39)

    def test_bundle_roundtrip_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bundle"
            write_bundle(output, self.summary, self.rows)
            summary, rows = load_bundle(output, DATASET, FOUR, NINE, V5B)
            self.assertEqual(summary["pending_count"], 39)
            self.assertEqual(rows, self.rows)
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_bundle(output, self.summary, self.rows)

    def test_review_status_cannot_be_self_certified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bundle"
            write_bundle(output, self.summary, self.rows)
            path = output / "review.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["review_status"] = "verified"
            path.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                                    for row in rows))
            with self.assertRaisesRegex(ValueError, "content drift"):
                load_bundle(output, DATASET, FOUR, NINE, V5B)

    def test_missing_reference_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"
            with self.assertRaises((ValueError, FileNotFoundError)):
                build_bundle(DATASET, FOUR, missing, V5B)


if __name__ == "__main__":
    unittest.main()
