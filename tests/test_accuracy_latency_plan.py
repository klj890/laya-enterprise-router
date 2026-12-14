"""Check proposed budgets using archived development observations only."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import plan_accuracy_latency as study
finally:
    sys.path.pop(0)


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(
            (study.REPORTS / "evaluation-protocol-v3.json").read_text()
        )

    def test_archived_projection(self):
        replay = study.main()
        archive = study.EVIDENCE / "accuracy-latency-design-2026-12-12.json"
        self.assertEqual(
            json.loads(json.dumps(replay)), json.loads(archive.read_text())
        )
        bounds = replay["long_action_bounds"]
        for panel, expected in [("long", (52, 8, 44)), ("independent", (14, 7, 7))]:
            b = bounds[panel]
            self.assertEqual(
                (b["required"], b["fallback_budget"], b["min_first_pass_net_gain"]),
                expected,
            )

    def test_surplus_in_one_bucket_cannot_offset_another(self):
        counts = {2: 24, 4: 24, 8: 24}
        result = study.repair_bound(
            counts, {2: 24, 4: 24, 8: 11}, self.protocol["thresholds"]
        )
        self.assertEqual(result["target"][8], 20)
        self.assertEqual(result["required"], 9)
        self.assertEqual(result["min_first_pass_net_gain"], 2)

    def test_bad_counts(self):
        with self.assertRaisesRegex(ValueError, "counts"):
            study.repair_bound(
                {2: 24, 4: 24, 8: 24}, {2: 25, 4: 0, 8: 0}, self.protocol["thresholds"]
            )

    def test_nearest_rank_and_incomplete_runs(self):
        times = {
            (i,) * k: {"seconds": i / 1000, "sizes": [k]}
            for k in (2, 4, 8)
            for i in range(1, 25)
        }
        limits = self.protocol["latency_budgets"]
        result = study.summarize(times, limits)
        self.assertEqual(result["p95_ms"], {2: 23, 4: 23, 8: 23})
        self.assertAlmostEqual(result["requests_per_s"], 80)
        times.popitem()
        with self.assertRaisesRegex(ValueError, "not matched"):
            study.summarize(times, limits)
        next(iter(times.values()))["seconds"] = float("nan")
        with self.assertRaisesRegex(ValueError, "latency"):
            study.summarize(times, limits)
