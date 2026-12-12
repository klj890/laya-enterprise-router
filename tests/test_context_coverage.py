"""A missing cell or a repeated empty history cannot demonstrate joint dependence."""
from pathlib import Path
import sys
import unittest


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_context_coverage as audit
            cls.audit = audit
        finally:
            sys.path.pop(0)

    def test_incomplete_cross_is_not_filled_in(self):
        rows = self.audit.panel("train")[:6]
        stats = self.audit.coverage(rows)
        self.assertEqual(stats["complete_cross"]["rows"], 4)
        self.assertEqual(stats["complete_cross"]["executions"], {"retrieve": 2, "direct": 2})
        self.assertEqual(stats["history_lookup_ceiling"], 2)
        incomplete = self.audit.coverage(rows[1:])
        self.assertGreater(incomplete["both"]["rows"], 0)
        self.assertEqual(incomplete["complete_cross"]["rows"], 0)

    def test_no_pooling_empty_histories_or_separate_families(self):
        rows = self.audit.panel("train")[:3]
        clipped = [dict(r, state=r["state"][-1:]) for r in rows]
        self.assertEqual(self.audit.coverage(clipped)["fixed_nonempty_history"]["rows"], 0)
        separated = [dict(r, scenario_family_id=r["id"], group_id=r["id"], conversation_id=r["id"])
                     for r in rows]
        self.assertEqual(self.audit.coverage(separated)["fixed_nonempty_history"]["rows"], 0)

    def test_rejects_held_data_and_conflicts(self):
        with self.assertRaisesRegex(ValueError, "training"):
            self.audit.coverage(self.audit.panel("validation"))
        row = self.audit.examples()[0]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.audit.coverage([row, dict(row, label="clarify")])
