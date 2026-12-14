"""R73–82 research checks using only archived development inputs."""

from pathlib import Path
import sys
import unittest
from collections import Counter
import numpy as np


class CrossCycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r73_train as train
            import r74_panel as panel
            import r77_binding as features
            import r81_score as score

            cls.train = train
            cls.panel = panel
            cls.sig = features
            cls.score = score
            cls.rows = panel.load()["primary"]
        finally:
            sys.path.pop(0)

    def test_balanced_controls(self):
        f = self.train.build()
        self.assertEqual(f, self.train.read(self.train.D / "train.json"))
        a, b = [self.train.expand(f, x) for x in ("repeat", "cross")]
        self.assertEqual(len(a), 768)
        self.assertEqual(
            [(r["h"], r["execution"], r["rid"]) for r in a],
            [(r["h"], r["execution"], r["rid"]) for r in b],
        )
        self.assertEqual(len(set(r["rid"] for r in a)), 768)
        self.assertEqual(len(self.train.counts(a)), 2)
        self.assertEqual(set(self.train.counts(b).values()), {48})
        self.assertEqual(len(self.train.counts(b)), 4)

    def test_isolation(self):
        train = self.train.expand(self.train.build(), "cross")
        for field in ("q", "h", "family"):
            self.assertFalse({r[field] for r in self.rows} & {r[field] for r in train})
        self.assertEqual(
            Counter(Counter(r["family"] for r in self.rows).values()), {30: 48}
        )

    def test_online_offline(self):
        rows = self.rows[::113]
        for mode in ("mask-bind", "inter-bind", "keep-plain", "inter-plain"):
            a = self.sig.measures(rows, mode)
            b = np.array(
                [self.sig.signals(r["q"], r["h"], mode) for r in rows], np.float32
            )
            np.testing.assert_array_equal(a, b)

    def test_interaction(self):
        for q, t in [("当前规定", 0), ("工单现在到哪一步", 1), ("工单到哪一步", 0)]:
            self.assertEqual(self.sig.signals(q, "", "inter-bind")[20], t)
            self.assertEqual(self.sig.signals(q, "", "mask-plain")[20], 0)
        self.assertEqual(self.sig.binding("q", ""), [0.0] * 13)

    def test_primary(self):
        rs = self.rows[:30]
        y = self.score.labels(rs)[0]
        p = np.eye(4)[y]
        for key, expected in [
            (None, (1, 1)),
            (("s0", "mention"), (0, 1)),
            (("s1", "valid"), (1, 0)),
            (("s1", "mention"), (0, 0)),
        ]:
            a = p.copy()
            for j, r in enumerate(rs):
                if key == (r["style"], r["kind"]):
                    a[j] = [0, 0, 1, 0]
            v = next(iter(self.score.per_family(rs, a).values()))
            self.assertEqual((v["A"], v["B"]), expected)

    def test_always_tool(self):
        v = self.score.per_family(self.rows, np.tile([0, 0, 1, 0], (1440, 1)))
        for r in v.values():
            self.assertEqual((r["A"], r["B"], r["live"], r["false_tool"]), (0, 0, 8, 8))

    def test_packet(self):
        text, labels = self.panel.blind()
        self.assertEqual(len(labels), 48)
        from hashlib import sha256

        self.assertEqual(
            sha256(text.encode()).hexdigest(),
            self.train.read(self.train.D / "review.json")["packet"],
        )

    def test_pairs(self):
        r = self.score.pair([("s", "d", 0, 1)] * 6 + [("s", "d", 1, 1)] * 2)
        self.assertEqual(
            (r["won"], r["lost"], r["delta"], r["p"]), (6, 0, 0.75, 0.03125)
        )
