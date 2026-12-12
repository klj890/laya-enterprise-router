"""The held-out unit is an entire template, and no metadata reaches text inference."""
from pathlib import Path
import sys
import unittest

import numpy as np


class TemplateTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_template_transfer
            from long_training_coverage import development_rows
            cls.t = validate_template_transfer
            cls.rows = list(development_rows())
        finally:
            sys.path.pop(0)

    def test_every_template_is_held_out_exactly_once(self):
        folds = self.t.fold_index(self.rows)
        self.assertEqual([folds.count(n) for n in range(6)], [32] * 6)
        for i in range(0, len(folds), 8):
            self.assertEqual(len(set(folds[i:i+8])), 1)
        with self.assertRaises(ValueError):
            self.t.fold_index(self.rows[:-1])

    def test_only_visible_query(self):
        row = self.rows[0]
        self.assertIn("银砂组", row["state"][-1]["content"])
        self.assertNotIn("银砂组", self.t.query(row))
        self.assertEqual(self.t.query(row), self.t.query(dict(row, id="x", label="retrieve", expected_execution="live_tool")))
        self.assertIn("图片质检", self.t.query(row))

    def test_center_weights_and_split(self):
        t = self.t
        rows = self.rows[:2] + self.rows[8:9]
        mapping = {r["id"]: r["scenario_family_id"] for r in rows}
        values = np.array([[1., 3.], [3., 1.], [4., 5.]])
        centers, _ = t.group_centers(values, rows, mapping)
        np.testing.assert_allclose(centers, [[2., 2.], [4., 5.]])
        with self.assertRaises(ValueError):
            t.group_centers(values, [dict(rows[0], split="validation"), *rows[1:]], mapping)
        with self.assertRaises(ValueError):
            t.group_centers(values, [dict(rows[0], label="retrieve"), *rows[1:]], mapping)

    def test_both_skip_subtypes_and_fixed_tie_order(self):
        t = self.t
        features = np.eye(4)
        head = t.cosine_head(features, ["retrieve", "skip", "skip", "clarify"])
        self.assertEqual(t.predict(head, features), ["retrieve", "skip", "skip", "clarify"])
        self.assertEqual(t.predict(head, np.ones((1, 4))), ["retrieve"])
