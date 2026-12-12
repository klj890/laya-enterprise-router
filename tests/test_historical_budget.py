from itertools import combinations, product
from pathlib import Path
import sys
import unittest


class HistoricalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(cls.root / "scripts"))
        try:
            import audit_historical_budget
            import export_research_equations
            cls.history = audit_historical_budget
            cls.export = export_research_equations
        finally:
            sys.path.pop(0)

    def test_F53_against_exhaustive_subset_search(self):
        for errors in product(range(3), repeat=5):
            rows = [dict(request_id=i, gold_action="skip", final_action="skip" if j >= e else "clarify")
                    for i, e in enumerate(errors) for j in range(2)]
            r = self.history.min_repairs(rows)
            options = [(n, sum(errors[i] for i in pick))
                       for n in range(6) for pick in combinations(range(5), n)
                       if sum(i in pick or not e for i, e in enumerate(errors)) >= 4]
            self.assertEqual((r["need_requests"], r["need_items"]), min(options))
            self.assertEqual(r["need_items"], min(items for n, items in options))

    def test_per_bucket_takes_precedence_over_total(self):
        rows = [dict(request_id=i, gold_action="retrieve", final_action="retrieve" if i < 9 else "clarify")
                for i in range(10) for _ in range(2 if i < 9 else 8)]
        r = self.history.min_repairs(rows)
        self.assertEqual((r["whole"], r["need_requests"], r["need_items"]), (9, 1, 8))
        self.assertEqual((r["class_min"], r["joint_lower"]), (7, 8))
        self.assertTrue(r["excluded"])

    def test_class_integer_thresholds(self):
        for k, n, required in (("retrieve", 126, 120), ("skip", 121, 109), ("clarify", 123, 111)):
            rows = [dict(request_id=i, gold_action=k, final_action="other") for i in range(n)]
            self.assertEqual(self.history.min_repairs(rows)["class_min"], required)

    def test_append_only_equations(self):
        text = self.export.render(18)
        self.assertEqual(text, (self.root / "reports/mathematical-methods-r18.tex").read_text())
        self.assertTrue(text.startswith(self.export.render(17)))
        self.assertEqual(text.count(r"\tag{"), 58)

