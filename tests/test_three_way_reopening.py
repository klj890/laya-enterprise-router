"""Synthetic arithmetic fixtures only. No fixture is used to train or select a model."""
from pathlib import Path
import sys
import unittest

import numpy as np


class ThreeWayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(cls.root / "scripts"))
        try:
            import audit_three_way_reopening
            import audit_visible_information
            import export_research_equations
            import validate_three_way_reopening
            cls.audit = audit_three_way_reopening
            cls.info = audit_visible_information
            cls.export = export_research_equations
            cls.study = validate_three_way_reopening
        finally:
            sys.path.pop(0)

    def test_view_boundaries(self):
        row = {"state": [{"role": "user", "content": "Q!"}]}
        self.assertEqual(self.study.messages(row, "history")[0]["content"], "")
        row["state"].insert(0, {"role": "assistant", "content": "A"})
        row["projection_components"] = {"shared": "H", "task": "Q!"}
        self.assertEqual(self.study.messages(row, "task")[0]["content"], "Q!")
        self.assertEqual(self.study.messages(row, "history")[0]["content"], "assistant：A\nH")
        self.assertEqual(self.study.messages(row, "full"), row["state"])

    def test_dual_scaling(self):
        a = np.eye(3)
        actual = self.study.dual(a, a[::-1])
        np.testing.assert_allclose(actual @ actual.T, a)
        with self.assertRaises(ValueError):
            self.study.dual(a, a[:2])

    def test_folds_exclude_their_own_material(self):
        keys = {k: [] for k in self.study.SEEDS+self.study.EXTRA+self.study.KEYS}
        keys.update(coverage=["a", "b", "b", "a"], short=["a"])
        counts = self.study.support(keys, [0, 1, 2, 0], True)
        self.assertEqual(counts["coverage"], 2)
        self.assertEqual(counts["short"], 1)
        self.assertEqual(sum(self.study.support(keys, [0, 1, 2, 0], False).values()), 0)

    def test_decision_order(self):
        self.assertEqual(self.audit.decide([1, 1, 1]), "retrieve")
        self.assertEqual(self.audit.decide([-1, 0, 0]), "skip")
        with self.assertRaises(ValueError):
            self.audit.decide([1, 1, float("nan")])

    def test_split_uses_request_size_with_mixed_input_and_reordered_prior(self):
        new = [dict(id=i, request_id=r, final_action="skip") for i, r in enumerate("aba")]
        old = [dict(r, final_action="retrieve") for r in reversed(new)]
        self.assertEqual([r["final_action"] for r in self.audit.split(new, old)], ["retrieve","skip","retrieve"])
        with self.assertRaises(ValueError):
            self.audit.split(new, old[:-1])

    def test_request_and_item_upper_bounds(self):
        a = [dict(id=i, request_id=0, final_action=action, gold_action="skip")
             for i, action in enumerate(("retrieve", "skip"))]
        b = [dict(p, final_action=a[1-i]["final_action"]) for i, p in enumerate(a)]
        counts = self.audit.upper({"a": a, "b": b})
        self.assertEqual((counts["single"], counts["per_item"], counts["correct"]), (0, 1, 2))

    def test_visible_upper_and_inconsistent_predictions(self):
        counts = self.info.bounds("aab", "RSR", "RRS")
        self.assertEqual((counts["unavoidable"], counts["residual"]), (1, 1))
        self.assertIsNone(self.info.bounds("aa", "RS", "RS")["residual"])
        self.assertEqual(self.info.bounds([(0,"a"),(1,"a")], "RS", "RS")["upper"], 2)

    def test_archived_formula_sources(self):
        for version in (13, 15, 16, 17):
            tex = self.export.render(version)
            self.assertEqual(tex, (self.root / f"reports/mathematical-methods-r{version}.tex").read_text())
        self.assertEqual(tex.count(r"\tag{"), 56)
        self.assertTrue(tex.startswith((self.root / "reports/mathematical-methods-r17-preregistered.tex").read_text()))

