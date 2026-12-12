"""Verify factorial contrasts cancel marginal signals and preserve fit conventions."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
from scripts.short_evidence_panel import panel


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_joint_supervision as study
            cls.study = study
        finally:
            sys.path.pop(0)

    def test_existing_crosses_only_and_no_validation(self):
        rows = panel("train")
        groups = self.study.squares(rows)
        # For each owner, either note condition may be paired with either
        # condition for the other owner. These are overlapping contrasts.
        self.assertEqual(len(set(groups)), 32 * 2 * 2)
        counts = Counter(i for group in groups for i in group)
        self.assertEqual(counts, Counter({i: 2 for i, r in enumerate(rows) if r["label"] != "clarify"}))
        self.assertEqual(sum(rows[a]["distractor"] == rows[b]["distractor"]
                             for a, b, _, _ in groups), 64)
        for group in groups:
            self.assertEqual(len({rows[i]["scenario_family_id"] for i in group}), 1)
        self.assertEqual(self.study.squares(rows[1:6]), [])
        with self.assertRaises(ValueError):
            self.study.squares(panel("validation"))

    def test_marginal_only_features_cannot_change_fit(self):
        t = self.study
        x = np.array([[1, 3], [1, 4], [2, 3], [2, 4]], dtype=np.float32)
        group = [(0, 1, 2, 3)]
        np.testing.assert_allclose(t.interaction(x, group), 0)
        rows = [dict(label=label, request_id=str(i)) for i, label in enumerate(("skip", "retrieve", "retrieve", "skip"))]
        pairs = [(0, 1)]
        original = t.fit_readout(x, rows, pairs=pairs, pair_weight=t.PAIR_WEIGHT)
        new = t.fit_joint(x, rows, pairs, group)
        np.testing.assert_allclose(original(x), new(x), atol=1e-10)

    def test_actual_interaction_matches_direct_least_squares(self):
        t = self.study
        x = np.array([[1., 0.], [2., 1.], [3., 1.], [4., 0.]])
        rows = [dict(label=label, request_id=str(i)) for i, label in enumerate(("skip", "retrieve", "retrieve", "skip"))]
        y = np.eye(3)[[1, 0, 0, 1]]
        def design(values):
            return np.vstack(((values - values.mean(0)) / 2, np.sqrt(.05) * (values[1] - values[0]),
                              np.sqrt(.05) * (values[0] - values[1] - values[2] + values[3]) / 2))
        coef = np.linalg.lstsq(np.vstack((design(x), np.sqrt(.001) * np.eye(2))),
                              np.vstack((design(y), np.zeros((2, 3)))), rcond=None)[0]
        actual = t.fit_joint(x, rows, [(0, 1)], [(0, 1, 2, 3)])
        np.testing.assert_allclose(actual(x), (x - x.mean(0)) @ coef + y.mean(0), atol=1e-10)
