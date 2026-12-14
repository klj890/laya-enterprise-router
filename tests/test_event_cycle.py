"""Development-only checks for R113–122. No local checkpoints required."""

import unittest
import sys
from pathlib import Path
import numpy as np


class EventCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r113_data as d
            import r115_events as e
            import r117_fit as f
            import r120_score as s

            cls.d, cls.e, cls.f, cls.s = d, e, f, s
            cls.rows = d.get(d.D / "panel.gz")
        finally:
            sys.path.pop(0)

    def test_rebuild(self):
        d = self.d
        self.assertEqual(self.rows, d.panel())
        self.assertEqual(len(self.rows), 4176)
        self.assertEqual(len(set(r["family"] for r in self.rows)), 144)
        self.assertEqual(len(d.blind(self.rows)), 384)
        train = d.get(d.D / "train.gz")
        self.assertEqual(len(train), 6624)
        self.assertFalse({r["q"] for r in self.rows} & {r["q"] for r in train})
        self.assertFalse(
            {r["family"] for r in self.rows} & {r["family"] for r in train}
        )

    def test_edits(self):
        for i in range(0, 4176, 29):
            a = self.rows[i : i + 29]
            self.assertEqual([r["tag"] for r in a], self.d.TAGS)
            self.assertEqual(
                sum(i != j for i, j in zip(a[0]["q"], a[16]["q"], strict=True)), 1
            )
            self.assertRegex(a[14]["q"], "[A-Za-z]")
            self.assertEqual(a[5]["h"].splitlines()[:-1], a[4]["h"].splitlines())
            self.assertNotIn(a[0]["a"], a[6]["h"].splitlines()[-1])
            self.assertEqual(a[27]["q"], a[28]["q"])
            self.assertNotEqual(a[27]["target"], a[28]["target"])

    def test_loss_pair_polarities(self):
        y = dict(zip(self.d.TAGS, self.d.Y, strict=True))
        for a, b in [v.split("/") for v in self.f.FLIP]:
            self.assertNotEqual(y[a], y[b])
        for a, b in [v.split("/") for v in self.f.SAME]:
            self.assertEqual(y[a], y[b])

    def test_events(self):
        q = "青苇东站的班车最晚几点到？"
        base = "青苇东站要求末班车20点到。"
        cancel = "青苇东站的规定已撤销。"
        hist = base + "\n" + cancel

        def status(h):
            return self.e.evidence(q, h)[1]

        self.assertEqual(status(hist)["active"], -1)
        self.assertEqual(status(hist + "\n青苇东站的原要求恢复生效。")["active"], 1)
        self.assertEqual(status(base + "\n举例：“" + cancel + "”")["event"], 0)
        self.assertEqual(status(base + "\n新港码头已撤销。")["event"], 0)

    def test_projection(self):
        p = np.array(
            [
                [0.4, 0.3, 0.2, 0.1],
                [0.1, 0.2, 0.3, 0.4],
                [0.1, 0.1, 0.1, 0.7],
                [0.55, 0.3, 0.1, 0.05],
            ]
        )
        self.assertEqual("".join(self.s.decode(p)), "DTCR")
        m = np.ones((144, 29), bool)
        np.testing.assert_equal(self.s.endpoint(m), np.ones(144))
        m[:, 1] = False
        np.testing.assert_allclose(self.s.endpoint(m), 1 / 3)

    def test_null_and_mirror(self):
        e = self.s.effects
        self.assertEqual(e(np.zeros(144))["p"], 1.0)
        v = np.tile([0.0, 0.0, 1.0, 0.0, -1.0, 1.0], 24)
        self.assertEqual(e(v)["p"], e(-v)["p"])
