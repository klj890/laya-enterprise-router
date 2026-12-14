"""Invariant tests for synthetic development R53–62."""

from pathlib import Path
import sys
import unittest
import numpy as np


class CycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r54_panel as panel
            import r53_features as feat
            import r61_analysis as analysis

            cls.f = feat
            cls.p = panel
            cls.a = analysis
        finally:
            sys.path.pop(0)
        cls.rows = panel.inputs()["Coast"]

    def test_locate_and_empty(self):
        self.assertEqual(
            self.f.select("甲站装卸", "丙村\n甲站装卸十件"), "甲站装卸十件"
        )
        self.assertEqual(self.f.select("甲", "乙\n辛"), "")
        self.assertEqual(self.f.select("乙", "乙两条\n乙三条"), "乙两条")

    def test_delete_and_replace(self):
        for x in self.rows:
            if x["kind"] != "system" or x["width"] != 8 or x["factor"] != "valid":
                continue
            ref = x["h"].splitlines()[x["assigned"][0][0]]
            views = {t["kind"]: t for t in self.p.counterfactual(x)}
            self.assertEqual(len(views["near"]["h"]), len(views["neutral"]["h"]))
            self.assertEqual(len(views["replace"]["h"]), len(x["h"]))
            for k, y in views.items():
                cut = k in ("delete", "replace")
                self.assertEqual(x["q"], y["q"])
                self.assertEqual(ref in y["h"].splitlines(), not cut)
                self.assertEqual(y["execution"], "retrieve" if cut else "direct")
                if not cut:
                    self.assertEqual(y["h"].splitlines()[y["assigned"][0][0]], ref)

    def test_no_labels_in_features(self):
        a = self.rows[:30]
        b = [
            dict(r, execution="x", assigned=[], family="foo", factor="a", slot=20)
            for r in a
        ]
        np.testing.assert_array_equal(self.f.lexical(a), self.f.lexical(b))

    def test_design_dimensions(self):
        a = self.rows[:3]
        z = self.f.lexical(a)
        self.assertEqual(self.f.design("L", None, z).shape, (3, 480))
        self.assertEqual(self.f.design("plus", np.zeros((3, 768)), z).shape, (3, 1248))

    def test_primary_both_required(self):
        y = self.a.labels(self.rows)[0]
        ref = np.eye(4)[y]
        struct = self.a.structure(self.rows)
        self.assertEqual(self.a.evaluate(self.rows, ref, struct)[0]["primary"], 48)
        for i, r in enumerate(self.rows):
            if r["kind"] == "delete":
                ref[i] = [0, 1, 0, 0]
        out = self.a.evaluate(self.rows, ref, struct)[0]
        self.assertEqual(out["primary"], 0)
        self.assertEqual(out["valid"], 48)
        self.assertEqual(out["exact"], 48)

    def test_paired_discordant(self):
        pairs = [("s", "x", 0, 1)] * 6
        self.assertEqual(self.a.paired(pairs, True)["p"], 0.03125)
        no = [("s", "x", 1, 1)] * 6
        self.assertEqual(self.a.paired(no, True)["ci"], [0.0, 0.0])
        self.assertEqual(self.a.paired(no, True)["p"], 1)

    def test_split_integrity(self):
        panels = self.p.inputs()
        a, b = (panels[s] for s in self.p.SOURCES)
        self.assertFalse({r["family"] for r in a} & {r["family"] for r in b})
        for rows in (a, b):
            self.assertEqual(list(map(len, self.a.structure(rows))), [384, 48, 32])
            self.assertEqual(len({x["id"] for x in rows}), len(rows))
