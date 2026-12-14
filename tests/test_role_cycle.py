"""R83–92 development tests."""

import unittest
import sys
from pathlib import Path
import numpy as np


class RoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r84_role as panel
            import r85_roles as train
            import r87_features as text
            import r91_eval as score

            cls.p = panel
            cls.t = train
            cls.x = text
            cls.s = score
            cls.rows = panel.panel()
        finally:
            sys.path.pop(0)

    def test_rebuild(self):
        self.assertEqual(self.p.pilot(), self.p.read(self.p.D / "pilot.json"))
        self.assertEqual(self.rows, self.p.load()["role"])
        self.assertEqual(len(self.rows), 5312)
        self.assertEqual(len({r["family"] for r in self.rows}), 64)

    def test_pairs(self):
        d = self.t.build()
        self.assertEqual(d, self.p.read(self.p.D / "extra.json"))
        for name in ("repeat", "roles"):
            rs = d[name]
            self.assertEqual(len({r["rid"] for r in rs}), 2016)
            for a, b in zip(rs[::2], rs[1::2], strict=True):
                self.assertEqual(
                    (a["family"], a["execution"]), (b["family"], b["execution"])
                )
                self.assertNotEqual(a["q"], b["q"])
            self.assertFalse(
                {r["family"] for r in self.rows} & {r["family"] for r in rs}
            )

    def test_header(self):
        for q in [
            "制度AB44怎么规定的？",
            "订单AB44到哪了？",
            "请问会话编号[AB44]有记录吗？",
        ]:
            self.assertEqual(self.x.clean(q, "scope"), q)
            for header in ("会话标记【UV09】 ", "会话编号[UV09] "):
                self.assertEqual(self.x.clean(header + q, "scope"), q)
                self.assertEqual(self.x.clean(header + q, "raw"), header + q)
        self.assertEqual(self.x.clean("制度AB44", "erase"), "制度")

    def test_binding(self):
        self.assertEqual(self.x.local("制度JW36", "制度FW27条款")[2:4], [False, True])
        self.assertEqual(
            self.x.local("制度JW36", "JW36无记录\n制度FW27为9天")[7], False
        )
        self.assertTrue(self.x.local("制度JW36", "制度JW36为9天")[7])

    def test_features(self):
        rows = self.rows[::191]
        for mode in ("raw", "scope", "erase", "legacy"):
            m = self.x.measures(rows, mode)
            self.assertEqual(m.shape[1], 63 if mode == "legacy" else 77)
            np.testing.assert_array_equal(
                m,
                np.array(
                    [self.x.features(r["q"], r["h"], mode) for r in rows], np.float32
                ),
            )

    def test_endpoints(self):
        rs = self.rows[:83]
        y = self.s.labels(rs)[0]
        for k, expected in [
            (None, (1, 1, 1)),
            ("header/s1/mention", (0, 1, 1)),
            ("swap/s1/valid", (1, 0, 1)),
            ("ref/ref/two", (1, 1, 0)),
        ]:
            a = np.eye(4)[y]
            if k:
                i = next(i for i, r in enumerate(rs) if r["id"].endswith(k))
                a[i] = [0, 1, 0, 0]
            v = next(iter(self.s.evaluate(rs, a).values()))
            self.assertEqual((v["A"], v["B"], v["ref"]), expected)

    def test_all_retrieve(self):
        v = next(
            iter(
                self.s.evaluate(self.rows[:83], np.tile([1, 0, 0, 0], (83, 1))).values()
            )
        )
        self.assertEqual(
            (v["A"], v["B"], v["ref"], v["header_same"], v["header_joint"]),
            (0, 0, 0, 16, 6),
        )

    def test_blind(self):
        _, packet = self.p.blind(self.rows)
        ids = [r["id"] for gs in packet for g in gs for r in g]
        self.assertEqual(len(ids), 960)
        self.assertEqual(len(set(ids)), 960)
