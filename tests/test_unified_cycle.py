"""Frozen development data checks only, no held-out corpus loads."""

import sys
import unittest
from pathlib import Path
from collections import Counter
import numpy as np


class UnifiedCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import r103_unified as data
            import r106_history as hist
            import r109_compare as stats

            from verify_unified_cycle import score_inputs

            cls.score_inputs = staticmethod(score_inputs)
            cls.d, cls.h, cls.s = data, hist, stats
            cls.rows = data.load()
        finally:
            sys.path.pop(0)

    def test_source(self):
        self.score_inputs()
        self.assertEqual(self.rows, self.d.panel())
        self.assertEqual(len(self.rows), 1104)
        self.assertEqual(len({(x["q"], x["h"]) for x in self.rows}), 1104)
        self.assertEqual(
            Counter(x["family"] for x in self.rows).most_common()[-1][1], 23
        )
        self.assertEqual(len(set(x["family"] for x in self.rows)), 48)
        self.assertEqual(self.d.read(self.d.D / "inventory.json")["exact_states"], [])

    def test_semantics(self):
        self.assertEqual("".join(self.d.route(x) for x in "RDTC"), "RSSC")
        labels = dict(zip(self.d.ORDER, self.d.GOLD, strict=True))
        for tag, keys in [
            ("C", "none two unpick garble"),
            ("T", "l live_valid"),
            ("R", "s mix mention expired wrong one pick revoke repick"),
            (
                "D",
                "valid mix_valid direct restore unrelated quote wrong_first wrong_last",
            ),
        ]:
            self.assertEqual(
                {k for k, v in labels.items() if v == tag}, set(keys.split())
            )
        for i in range(0, len(self.rows), 23):
            items = {r["kind"]: r for r in self.rows[i : i + 23]}
            for pair in [
                "s valid mention expired wrong revoke restore",
                "none one two pick unpick repick",
                "l live_valid",
            ]:
                self.assertEqual(len({items[k]["q"] for k in pair.split()}), 1)

    def test_review(self):
        ans = self.d.read(self.d.D / "blind.json")
        self.assertEqual(len(ans["labels"]), 720)
        self.assertEqual(len(ans["updated"]), 65)
        self.assertEqual(len(self.d.blind(self.rows)), 720)
        self.assertEqual(len(self.d.read(self.d.D / "timed.json")), 144)

    def test_family_balance(self):
        all_correct = "".join(r["y"] for r in self.rows)
        perfect = self.s.describe(self.rows, all_correct, set())
        self.assertEqual(perfect["ba"], 1.0)
        self.assertEqual(perfect["four"], 720)
        self.assertEqual(set(perfect["pairs"].values()), {48})
        always = self.s.describe(self.rows, "R" * len(self.rows), set())
        self.assertAlmostEqual(always["ba"], 1 / 3)
        self.assertEqual(always["micro"], 336)
        self.assertEqual(always["pairs"]["rule"], 0)

    def test_holm(self):
        np.testing.assert_allclose(
            self.s.holm([0.02, 0.005, 0.03, 0.8]), [0.06, 0.02, 0.06, 0.8]
        )

    def test_mechanism(self):
        for k in ("choose", "revoke"):
            x, z = self.h.train_rows(k)
            self.assertEqual((len(x), len(z)), (192, 96))
            self.assertFalse(set(x + z) & {(r["q"], r["h"]) for r in self.rows})
        rng = np.random.default_rng(25)
        a = rng.normal(size=(10, 5))
        y = np.tile([-1.0, 1.0], 5)
        for alpha in (0, 1):
            g = a - a.mean(0)
            diff = a[1::2] - a[::2]
            t = np.linalg.solve(
                g.T @ g + 2 * alpha * diff.T @ diff + np.eye(5) * 0.01,
                g.T @ y + 4 * alpha * diff.sum(0),
            )
            np.testing.assert_allclose(self.h.fit(a, alpha)(a), g @ t, atol=1e-10)
