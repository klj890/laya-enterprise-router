import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r133_input import train, singles, paired, collisions, sample, verify
from r137_fit import ridge, weights, folds, select
from r139_score import exact, metric


class SingleCycle(unittest.TestCase):
    def test_locked(self):
        verify()
        self.assertEqual(sum(r["y"] == "U" for r in singles()), 8)
        self.assertEqual(sum(bool(r["why"]) for r in singles()), 8)

    def test_history(self):
        batch = list(paired())
        self.assertEqual(collisions(batch)["conflicts"], 0)
        self.assertEqual(collisions(batch, True)["unavoidable"], 28)

    def test_fold(self):
        rows = train()
        f = folds(rows)
        groups = sample(rows)
        self.assertEqual(sum(r["group"] in groups for r in rows), 300)
        self.assertEqual(len(set((x["group"], j) for x, j in zip(rows, f))), 700)

    def test_weights(self):
        origin = np.array([True, False, False, False])
        w = weights(origin, origin, "equal")
        self.assertAlmostEqual(w[0], w[1:].sum())

    def test_intercept(self):
        x = np.ones((3, 4))
        w, b = ridge(x, np.eye(3), np.array([1, 2, 1]))
        np.testing.assert_allclose(x[0] @ w + b, [0.25, 0.5, 0.25])

    def test_bias_tie(self):
        self.assertEqual(select(np.arange(3), np.eye(3))[0], 0)

    def test_false_trigger(self):
        m = metric(np.array([0, 1, 2, 2]), np.array([1, 0, 0, 2]))
        self.assertEqual(m["fpr"], 2 / 3)
        self.assertEqual(m["clarify"], 0.5)
        self.assertEqual(m["recall"], 0)

    def test_exact(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(exact(0, 5), 0.0625)
        self.assertEqual(exact(3, 4), exact(4, 3))

    def test_ranking_ties(self):
        from r140_rank import limits

        a = limits(np.zeros((10, 3)), np.array([True] * 5 + [False] * 5))
        self.assertEqual((a["min_fp"], a["max_tp"]), (5, 0))

    def test_existing_strategy(self):
        from r133_input import D, read

        self.assertFalse(
            read(D.parent.parent.parent / "checkpoints/run-3/policy.json")["enabled"]
        )
