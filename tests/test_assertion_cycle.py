"""R63–72 offline research invariants."""

from pathlib import Path
import sys
import unittest
import numpy as np


class AssertionCycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r64_panel as panel
            import r65_signals as signals
            import r71_score as score
            import r71_audit as audit
            import r71_cue as cue

            cls.pan = panel
            cls.signals = signals
            cls.score = score
            cls.audit = audit
            cls.cue = cue
        finally:
            sys.path.pop(0)
        cls.rows = panel.load()["fresh"]

    def test_crossed_design(self):
        g = self.pan.group(self.rows, lambda r: r["family"])
        self.assertEqual(len(g), 96)
        for f, rows in g.items():
            self.assertEqual(len(rows), 30)
            self.assertEqual(len({r["id"] for r in rows}), 30)
            orig = [r for r in rows if self.pan.original(r)]
            self.assertEqual(len({r["q"] for r in orig}), 1)
            self.assertEqual(sum(r["execution"] == "direct" for r in orig), 1)

    def test_no_index_length_confound(self):
        a = [r for r in self.rows if r["index"] == "neutral"]
        b = [r for r in self.rows if r["index"] == "echo"]
        for x, y in zip(a, b, strict=True):
            self.assertEqual(
                (x["q"], x["execution"], len(x["h"])),
                (y["q"], y["execution"], len(y["h"])),
            )
            self.assertEqual(x["h"].rsplit("\n", 1)[0], y["h"].rsplit("\n", 1)[0])

    def test_negative_evidence_can_abstain_internally(self):
        fn = self.signals.signals
        self.assertEqual(
            fn("甲仓限额", "甲仓限额已作废", "null"), fn("甲仓限额", "", "null")
        )
        self.assertNotEqual(
            fn("甲仓限额", "甲仓限额已作废\n甲仓限额为8元", "null"),
            fn("甲仓限额", "", "null"),
        )
        self.assertEqual(len(fn("甲仓限额", "", "new")), 50)

    def test_boolean_column(self):
        for r in self.rows[::19]:
            for mode in ("raw", "new", "null"):
                self.assertEqual(
                    self.signals.signals(r["q"], r["h"], mode)[20], self.cue.cue(r["q"])
                )

    def test_four_way_requires_all_cells(self):
        rs = self.rows[:30]
        y = self.score.labels(rs)[0]
        p = np.eye(4)[y]
        f = rs[0]["family"]
        self.assertEqual(self.score.fresh(rs, p)[f]["q_plain"], 1)
        p[0] = [1, 0, 0, 0]
        self.assertEqual(self.score.fresh(rs, p)[f]["q_plain"], 0)

    def test_coarse_before_fine(self):
        p = np.array(
            [
                [0.45, 0.29, 0.26, 0],
                [0.4, 0.3, 0.1, 0.2],
                [0.1, 0.25, 0.35, 0.3],
                [0, 0.1, 0.1, 0.8],
            ]
        )
        np.testing.assert_array_equal(self.audit.actions(p), [1, 0, 2, 3])

    def test_zero_and_nonzero_discordant(self):
        ns = [("a", "b", 1, 1)] * 12
        self.assertEqual(self.score.pair(ns)["p"], 1)
        self.assertEqual(self.score.pair([("a", "b", 0, 1)] * 6)["p"], 0.03125)

    def test_family_isolation(self):
        d = self.pan.read(self.pan.D / "fit.json")["models"]
        groups = {k: set(v["groups"]) for k, v in d.items()}
        for seed in (42, 17, 73):
            for order in (0, 6801, 6802):
                small, half = [groups[f"new-111-{order}-{n}-{seed}"] for n in (2, 4)]
                self.assertTrue(small < half < groups[f"new-111-0-8-{seed}"])
        self.assertTrue(
            all(len(r["losses"]) == 240 and r["rows"] % 128 == 0 for r in d.values())
        )
