import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r143_data import audit, verify, train, fresh, MAIN
from r146_fit import weights, select, inner
from r137_fit import folds
from r150_score import detail, interval


class RankCycle(unittest.TestCase):
    def test_audit(self):
        verify()
        d = audit()
        self.assertEqual(d["full"]["conflicts"], 0)
        self.assertEqual(d["groups"]["history"]["question"]["unavoidable"], 24)

    def test_unknown(self):
        self.assertEqual(sum(bool(r.get("why")) for r in fresh()), 6)

    def test_group_folds(self):
        a = train()
        self.assertEqual(len(set((i, r["group"]) for i, r in zip(folds(a), a))), 700)

    def test_weights(self):
        y = np.tile(np.repeat(np.arange(3), 4), 2)
        origin = np.arange(24) < 12
        w = weights(MAIN, y, origin, np.arange(24))
        for v in [True, False]:
            for j in range(3):
                group = w[(origin == v) & (y == j)]
                self.assertAlmostEqual(group.sum(), 1 / 6)
                self.assertAlmostEqual(group[-1] / group[0], 3 if j else 1)

    def test_inner_excludes_validation(self):
        x = np.random.default_rng(145).normal(size=(60, 5))
        fold = np.arange(60) % 5
        y = np.arange(60) % 3
        src = np.arange(60) < 30
        m = inner(x, y, src, fold)
        y[fold == 2] = (y[fold == 2] + 1) % 3
        changed = inner(x, y, src, fold)
        np.testing.assert_allclose(m[fold == 2], changed[fold == 2])

    def test_tie_selector(self):
        y = np.tile([0, 1, 2], 2)
        d, _ = select(np.eye(3)[y], y, np.arange(6) < 3)
        self.assertEqual(d["bias"], 0)

    def test_limits(self):
        y = np.array([0, 0, 1, 2])
        z = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0], [-1, 0, 1]])
        a = detail(z, y)
        self.assertEqual(a["min_fp"], 1)
        self.assertEqual(a["max_tp"], 1)

    def test_paired_null(self):
        y = np.array([0, 0, 1, 2])
        z = np.eye(3)[y]
        rows = [dict(domain="d", group=i // 2) for i in range(4)]
        self.assertEqual(
            interval(rows, range(4), y, z, z, False)["delta"], [[0.0, 0.0], [0.0, 0.0]]
        )

    def test_label_free_decision(self):
        r = next(fresh())
        self.assertEqual(set(r["state"][0]), {"role", "content"})
