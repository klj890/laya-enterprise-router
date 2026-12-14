"""Frozen synthetic verification with no runtime or held-out model access."""

from pathlib import Path
import sys
import unittest
import numpy as np


class BindingCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r123_panel as p
            import r125_binding as b
            import r130_score as s

            cls.p, cls.b, cls.s = p, b, s
            cls.rows = p.get(p.D / "panel.gz")
        finally:
            sys.path.pop(0)

    def test_families(self):
        d = self.p
        self.assertEqual(len(self.rows), 15744)
        main, cross, all8 = d.panel()
        self.assertEqual(self.rows[:9504], main + cross + all8)
        self.assertEqual(len({r["family"] for r in main}), 216)
        self.assertEqual(len({(r["q"], r["h"]) for r in main}), 6912)
        train = d.get(d.D / "train.gz")
        self.assertEqual(len(train), 9696)
        self.assertFalse({r["family"] for r in main} & {r["family"] for r in train})
        self.assertFalse({r["q"] for r in main} & {r["q"] for r in train})

    def test_counterfactual(self):
        for i in range(0, 6912, 32):
            rs = self.rows[i : i + 32]
            self.assertEqual("".join(r["y"] for r in rs[:8]), "RDDRDRDR")
            for a, b in [(0, 1), (2, 3), (6, 7)]:
                lft, rgt = rs[a], rs[b]
                self.assertEqual(lft["q"], rgt["q"])
                x, y = lft["h"].splitlines(), rgt["h"].splitlines()
                self.assertEqual(x[:-1], y[:-1])
                old, new = ("f", "g") if a == 6 else ("a", "b")
                self.assertEqual(x[-1].replace(lft[old], lft[new]), y[-1])
            self.assertEqual(rs[11]["h"], rs[21]["h"])
            self.assertEqual(
                sum(a != b for a, b in zip(rs[11]["q"], rs[23]["q"], strict=True)), 1
            )

    def test_direction(self):
        b = self.b
        q = "星河茶馆的营业时段按规定怎么定？"
        h = "星河茶馆的营业时段为下午。\n"

        def active(s):
            p = b.read_scope(q, h + s)
            return b.features(p, "joint", [0.0] * 40)[0][8]

        self.assertEqual(active("星河茶馆的营业时段已废止。"), -1)
        self.assertEqual(active("星海茶馆的营业时段已废止。"), 0)
        self.assertEqual(active("星河茶馆的交接时段已废止。"), 0)
        self.assertEqual(
            active("星河茶馆的营业时段已废止。\n星河茶馆的营业时段恢复。"), 1
        )
        self.assertEqual(active("例句：“星河茶馆的营业时段已废止。”"), 0)

    def test_blind_counts(self):
        for i, name in enumerate(self.p.AUTH):
            cases = self.p.blind(self.rows[:6912], i)
            self.assertEqual(len(cases), 128)
            self.assertTrue(all(r["author"] != name for r in cases))
            self.assertEqual(
                len(self.p.read(self.p.D / (name + ".review.json"))["labels"]), 128
            )

    def test_endpoint(self):
        self.assertEqual(self.s.endpoints(np.array([[1, 1, 0, 1]], bool))[0], 0.5)
        self.assertEqual(self.s.endpoints(np.ones((3, 4), bool)).sum(), 3)
        self.assertEqual(self.s.stats(np.zeros(216))["p"], 1.0)

    def test_old_anchors(self):
        p = self.p
        with np.load(p.D / "scores.npz") as new, np.load(p.PREV / "scores.npz") as old:
            for a, b in [("R92", "R92"), ("R122", "event-direction-42")]:
                np.testing.assert_array_equal(
                    self.s.decode(new[a][9504:15168]), self.s.decode(old[b])
                )
