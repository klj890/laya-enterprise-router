"""R93–102 research-only tests."""

import unittest
from pathlib import Path
import sys
import numpy as np


class NaturalCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r93_fitdata as fit
            import r94_panel as panel
            import r101_score as score

            cls.f = fit
            cls.p = panel
            cls.s = score
            cls.rows = panel.panel()
        finally:
            sys.path.pop(0)

    def test_controls(self):
        a = self.f.read(self.f.D / "extra.json")["arms"]
        ref = a["natural-cross"]
        for k, rows in a.items():
            self.assertEqual(
                rows, self.f.build(k.startswith("tagged"), k.endswith("cross"))
            )
            self.assertEqual(
                [(r["rid"], r["execution"]) for r in rows],
                [(r["rid"], r["execution"]) for r in ref],
            )
            self.assertEqual(len(set(r["rid"] for r in rows)), 2016)
            for x, y in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(
                    (x["family"], x["execution"]), (y["family"], y["execution"])
                )

    def test_cross(self):
        a = self.f.build(False, False)
        b = self.f.build(False, True)
        for r, t in zip(a, b, strict=True):
            self.assertEqual(r["q"], t["q"])
            if r["h"] != t["h"]:
                self.assertEqual(t["execution"], "live_tool")
        self.assertEqual(
            self.f.audit(b)["identity"]["different"], {"retrieve": 96, "live_tool": 192}
        )
        self.assertEqual(self.f.audit(a)["identity"]["different"], {"retrieve": 96})
        self.assertEqual(self.f.pilot()["approx"], 74)

    def test_margin_pairs(self):
        d = {r["rid"]: r for r in self.f.build(False, True)}
        for i in range(48):
            for j in range(2):
                for k, left, right in [
                    ("s0", "valid", "swap"),
                    ("s1", "valid", "swap"),
                    ("ref", "one", "two"),
                ]:
                    a, b = [d[f"aug/{i}/{k}/{h}/{j}"] for h in (left, right)]
                    self.assertEqual(a["q"], b["q"])
                    self.assertNotEqual(a["execution"], b["execution"])

    def test_families(self):
        self.assertEqual(self.p.load()["natural"], self.rows)
        self.assertEqual(len({r["id"] for r in self.rows}), 5280)
        self.assertEqual(len({r["family"] for r in self.rows}), 80)
        self.assertFalse(
            {r["family"] for r in self.f.build(False, True)}
            & {r["family"] for r in self.rows}
        )

    def test_blind(self):
        _, gold = self.p.blind(self.rows)
        self.assertEqual(len({r["id"] for b in gold for g in b for r in g}), 640)
        self.assertEqual([len(x) for x in gold[0]], [2, 2, 4])

    def test_endpoints(self):
        rs = self.rows[:66]
        y = self.s.labels(rs)[0]
        for key, want in [
            (None, (1, 1)),
            ("swap/s/valid", (0, 1)),
            ("same/l/valid", (1, 0)),
        ]:
            a = np.eye(4)[y]
            if key:
                a[next(i for i, r in enumerate(rs) if r["id"].endswith(key))] = [
                    0,
                    1,
                    0,
                    0,
                ]
            v = next(iter(self.s.natural(rs, a).values()))
            self.assertEqual((v["A"], v["B"]), want)

    def test_stable_is_not_correct(self):
        v = next(
            iter(
                self.s.natural(self.rows[:66], np.tile([1, 0, 0, 0], (66, 1))).values()
            )
        )
        self.assertEqual(
            (v["prefix_stable"], v["prefix_joint"], v["A"], v["B"], v["ref"]),
            (8, 3, 0, 0, 0),
        )

    def test_timing_inputs(self):
        items = self.p.read(self.f.D / "timed.json")
        self.assertEqual(len(items), 368)
        self.assertEqual(len(set(r["id"] for r in items)), 368)
        self.assertEqual(sum(r["n"] == 1 for r in items), 320)
