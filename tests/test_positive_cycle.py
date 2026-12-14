import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r153_inputs import audit, fresh, verify, groups, ARMS
from r156_train import difference, weights
from r160_score import point
from r146_fit import weights as old_weights


class PositiveCycle(unittest.TestCase):
    def test_inventory(self):
        verify()
        d = audit()
        self.assertEqual(d["counts"], dict(R=400, S=400, C=80, U=16))
        self.assertEqual(d["same_last_train"], 0)

    def test_isolation(self):
        rows = list(fresh())
        ix = groups(rows)
        self.assertEqual(len(ix["new"]), 880)
        self.assertEqual(len(ix["RS"]), 800)
        for i in ix["new"]:
            self.assertNotEqual(rows[i]["y"], "U")
            self.assertEqual(len(rows[i]["state"]), 1)
            self.assertEqual(set(rows[i]["state"][0]), {"role", "content"})

    def test_timing_balance(self):
        rows = [r for r in fresh() if r["timed"]]
        self.assertEqual(len(rows), 176)
        self.assertEqual(sum(r["y"] == "C" for r in rows), 16)

    def test_mass(self):
        y = np.tile(np.repeat(np.arange(3), 4), 3)
        origin = np.arange(36) < 12
        for k in ARMS:
            w = weights(k, y, origin, np.arange(36))
            for src in [True, False]:
                for a in (0, 1, 2):
                    self.assertAlmostEqual(w[(origin == src) & (y == a)].sum(), 1 / 6)

    def test_difficulty(self):
        y = np.tile(np.repeat(np.arange(3), 4), 2)
        origin = np.arange(24) < 12
        m = np.arange(24)
        w = weights("both-max", y, origin, m)
        self.assertAlmostEqual(w[0] / w[3], 3)
        self.assertAlmostEqual(w[7] / w[4], 3)
        self.assertAlmostEqual(w[11] / w[8], 3)
        np.testing.assert_array_equal(
            weights("neg-smooth", y, origin, m),
            old_weights("equal-hard-rank", y, origin, m),
        )

    def test_max_action(self):
        z = torch.tensor([[1.0, 1.0, -2.0], [2.0, 4.0, -1.0], [3.0, -1.0, 4.0]])
        self.assertTrue(torch.equal(difference(z, "max") >= 0, z.argmax(1) == 0))
        self.assertTrue((difference(z, "smooth") <= difference(z, "max")).all())

    def test_full_tie_block(self):
        m = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        y = np.array([0, 0, 1, 2, 0])
        self.assertEqual(point(m, y, list(range(5)), 95), 2)

    def test_tail_position(self):
        m = np.arange(400, dtype=float)
        y = np.r_[np.zeros(400), 1, 2]
        self.assertEqual(point(np.r_[m, 19.0, 20.0], y, range(402), 95), 1)
