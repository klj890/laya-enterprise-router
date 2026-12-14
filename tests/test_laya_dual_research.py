"""No model load or reserved data required for the research scoring invariants."""

import unittest
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class DualAssay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import r52_evaluate as ev
            import r52_audit as audit

            cls.a = audit
            cls.e = ev
        finally:
            sys.path.pop(0)

    def test_versions_equal_on_actual_inputs(self):
        path = ROOT / "reports/evidence/r47"
        a, b = [self.e.read(path / (s + ".json")) for s in ("0.3.21", "0.6.0")]
        self.assertEqual(len(a["p"]), 240)
        self.assertEqual(a["ids_sha"], b["ids_sha"])
        self.assertEqual(a["actions"], b["actions"])
        self.assertEqual(a["truncated"], b["truncated"])
        self.assertLessEqual(np.max(np.abs(np.asarray(a["p"]) - b["p"])), 1e-5)

    def test_disjoint_complete_components(self):
        parts = self.e.read(ROOT / "reports/evidence/r48/partition.json")
        partitions = {}
        for s, c, i in parts.values():
            self.assertEqual(partitions.setdefault(c, s), s)
            self.assertEqual(s, "fit" if i < 8 else "temp" if i < 11 else "conf")
        self.assertEqual(
            sorted(list(partitions.values()).count(k) for k in ("fit", "temp", "conf")),
            [24, 40, 64],
        )

    def test_frozen_authors(self):
        x = self.e.read(self.e.D / "lock.json")
        for name, h in x["sources"].items():
            self.assertEqual(self.e.sha(ROOT / name), h)

    def test_route_aggregation_ties_and_order(self):
        x = np.array(
            [
                [0.375, 0.25, 0.125, 0.25],
                [0.125, 0.25, 0.5, 0.125],
                [0.125, 0.375, 0.375, 0.125],
            ]
        )
        p = self.e.predict(x, dict(T=1, q=0.5))
        self.assertEqual(p["e"].tolist(), [0, 2, 1])
        self.assertEqual(p["a"].tolist(), [0, 1, 1])
        np.testing.assert_array_equal(self.a.unpack(x), p["e"])

    def test_temperature_does_not_relabel(self):
        raw = np.array([[0.15, 0.36, 0.36, 0.13], [0.03, 0.02, 0.01, 0.94]])
        for t in (0.5, 1.0, 5.0):
            v = self.e.predict(raw, dict(T=t, q=0.5))
            np.testing.assert_array_equal(v["z"].argmax(1), v["a"])
            np.testing.assert_allclose(v["z"], self.a.scaled(v["p"], t))

    def test_any_uncertain_task_escalates_whole_request(self):
        rows = [dict(rid=k) for k in ["x", "x", "y"]]
        fast = self.e.predict(
            np.array([[0.99, 0.01, 0, 0], [0.4, 0.3, 0.1, 0.2], [0.99, 0.01, 0, 0]]),
            dict(T=1, q=0.5),
        )
        slow = self.e.predict(np.array([[0.01, 0, 0, 0.99]] * 3), dict(T=1, q=0.5))
        p, ix = self.e.mix(rows, fast, slow)
        self.assertEqual(ix.tolist(), [True, True, False])
        self.assertEqual(p["e"].tolist(), [3, 3, 0])

    def test_ambiguous_set_is_not_a_success(self):
        raw = np.array([[0.4, 0.3, 0.1, 0.2]])
        v = self.e.predict(raw, dict(T=1, q=0.85))
        t = self.e.metrics([dict(family="a", rid="id", execution="clarify")], v, [0])
        self.assertEqual(
            (t["auto"], t["covered"], t["correct"], t["review_requests"]), (0, 1, 0, 1)
        )

    def test_exact_pairing_and_null(self):
        g = {f"T-{i}": dict(domain="ops", axis="field", both=0) for i in range(32)}
        x = self.e.paired(g, g, "both", True)
        self.assertEqual(x["p"], 1.0)
        self.assertEqual(x["ci"], [0.0, 0.0])
        h = {k: dict(v, both=1) for k, v in g.items()}
        d = self.e.paired(g, h, "both", True)
        self.assertEqual(d["p"], 2 / 2**32)
        self.assertEqual(d["delta"], 1.0)

    def test_four_grid_requires_direct_not_tool(self):
        rows = [
            dict(
                family="x",
                kind="quad",
                domain="ops",
                axis="object",
                row=i,
                col=j,
                primary=i == 1,
            )
            for i in (0, 1)
            for j in (0, 1, 2)
        ]
        a = self.e.quad(rows, dict(e=[1, 0, 1, 0, 2, 1]))["x"]
        self.assertEqual((a["both"], a["four"], a["retrieve"]), (0, 0, 1))
        b = self.e.quad(rows, dict(e=[1, 0, 1, 0, 1, 1]))["x"]
        self.assertEqual((b["both"], b["four"], b["retrieve"]), (1, 1, 1))
