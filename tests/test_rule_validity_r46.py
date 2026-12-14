"""Regression checks with handcrafted arrays only; no protected evaluation files."""

from pathlib import Path
import sys
import unittest
import numpy as np
import torch


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r41_cases as cases
            import r43_heads as fit
            import r43_evaluate as metrics
            import r44_selector as selector
            import r45_latency as timing
            import r46_stats as stats

            cls.c, cls.h, cls.m, cls.s, cls.t, cls.a = (
                cases,
                fit,
                metrics,
                selector,
                timing,
                stats,
            )
        finally:
            sys.path.pop(0)

    def test_casefolded_storage(self):
        stems = [self.h.stem(k + "42").casefold() for k in self.h.ARMS]
        self.assertEqual(len(stems), len(set(stems)))

    def test_projection_conflict_bound(self):
        rows = [dict(q="计划", execution=y) for y in ["direct", "retrieve", "retrieve"]]
        self.assertEqual(
            self.c.bound(rows, lambda r: r["q"]),
            dict(unique=1, n=3, conflicts=1, best=2),
        )

    def test_group_isolation(self):
        rows = [dict(kind="quad", domain="ops", component=k // 2) for k in range(16)]
        folds = self.h.partition(rows)
        self.assertEqual(folds[::2], folds[1::2])
        self.assertEqual(set(folds), set(range(4)))

    def test_mask_missing_information(self):
        self.assertEqual(self.h.targets(dict(factor="ambiguous")), [-1] * 6)
        self.assertEqual(
            self.h.targets(dict(factor="invalid", axis="time")), [1, 1, 1, 0, 0, 1]
        )
        self.assertEqual(self.h.targets(dict(factor="missing")), [-1] * 5 + [0])

    def test_equal_size_and_conservation(self):
        for a in self.h.ARMS:
            net = self.h.Judge(a)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 86410)
            p = net(torch.zeros(2, 2305))[0].exp()
            self.assertTrue(torch.allclose(p.sum(1), torch.ones(2)))

    def test_route_ties_and_execution(self):
        self.assertEqual(self.h.act([0.375, 0.125, 0.25, 0.25]), "retrieve")
        self.assertEqual(self.h.act([0.25, 0.25, 0.25, 0.25]), "direct")
        self.assertEqual(self.h.act([0.25, 0.125, 0.375, 0.25]), "live_tool")

    def test_selection_and_alternative_sets(self):
        self.assertEqual(self.s.choose([0.2, 0.5, 0.4, 0.7], 0.3, 2), [1, 3])
        self.assertEqual(self.s.choose([0.2], 0.3, 2), [])
        report = self.s.accuracy(
            [dict(sets=[[0, 1], [2]]), dict(sets=[[]]), dict(sets=[[0, 1]])],
            [[2], [1], [0]],
        )
        self.assertEqual([report[x] for x in ("exact", "covered", "false")], [1, 1, 1])

    def test_strict_pair_tool_is_wrong(self):
        req = []
        for i in (0, 1):
            for j in (0, 1, 2):
                e = "direct" if j in (i, 2) else "retrieve"
                req.append(
                    dict(
                        row=i,
                        col=j,
                        primary=i == 0,
                        axis="time",
                        family="f",
                        domain="ops",
                        source="dev",
                        split="validation",
                        component="c",
                        kind="quad",
                        frags=["h"],
                        tasks=[dict(q="q", execution=e)],
                        id=str(i) + str(j),
                    )
                )
        rows = self.c.flatten(req)
        pred = [r["execution"] for r in rows]
        p = np.eye(4)[[self.c.E.index(a) for a in pred]]
        ok = self.m.family_data(req, rows, pred, p)["quad"]["f"]
        self.assertTrue(ok["both"] and ok["all4"])
        pred[0] = "live_tool"
        p[0] = [0, 0, 1, 0]
        bad = self.m.family_data(req, rows, pred, p)["quad"]["f"]
        self.assertFalse(bad["both"] or bad["all4"])
        self.assertEqual(ok["interaction"], bad["interaction"])

    def test_weighted_probability_and_error_bound(self):
        p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        v = self.m.calibration(p, [0, 0], np.array([1.0, 0.5]))
        self.assertAlmostEqual(v["brier"], 2 / 3)
        self.assertAlmostEqual(v["ece"], 1 / 3)
        self.assertEqual(v["bins"][-1][0], 2)
        rs = [dict(action="retrieve", width=1, request=i) for i in range(32)]
        item = self.m.panel(
            rs, list(range(32)), ["retrieve"] + ["skip"] * 31, np.eye(3)[[0] + [1] * 31]
        )
        self.assertEqual([item[k] for k in ("ideal", "repairs")], [4, 25])

    def test_paired_null_and_bounds(self):
        self.assertEqual(self.a.exact(0, 0), 1)
        self.assertEqual(self.a.exact(6, 0), 0.03125)
        self.assertEqual(self.a.exact(5, 3), self.a.exact(3, 5))
        self.assertIsNone(self.a.interval([0] * 29, ["x"] * 29))
        self.assertEqual(self.a.interval([1] * 32, ["a"] * 16 + ["b"] * 16), [1, 1])

    def test_nearest_rank(self):
        v = self.t.summarize(
            [
                dict(panel="8", ms=i, logs=[[1, 2, 3]], reason=None, aligned=True)
                for i in range(1, 21)
            ]
        )
        self.assertEqual(v["8"]["quantiles"], [10, 19, 20, 20])
        self.assertEqual(v["8"]["rows_tokens_padded"], [20, 40, 60])
