import json
import tempfile
from pathlib import Path
import unittest

from enterprise_router.protocol import (build_freeze_manifest, cluster_bootstrap_interval,
                                         ceil_to_five, final_action_metrics, gate_results,
                                         nearest_rank_percentile, wilson_interval)


class ProtocolTests(unittest.TestCase):
    def test_wilson_boundary_and_empty_support(self):
        empty = wilson_interval(0, 0)
        self.assertEqual(empty["status"], "not_evaluable")
        interval = wilson_interval(190, 200)
        self.assertAlmostEqual(interval["estimate"], .95)
        self.assertAlmostEqual(interval["lower"], .9104, places=4)
        self.assertAlmostEqual(interval["upper"], .9726, places=4)
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)

    def test_cluster_bootstrap_is_deterministic_and_requires_support(self):
        rows = [{"scenario_family_id": f"family-{index}", "numerator": index % 3 != 0,
                 "denominator": 1} for index in range(40)]
        first = cluster_bootstrap_interval(rows, iterations=500, seed=7)
        second = cluster_bootstrap_interval(rows, iterations=500, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ok")
        self.assertLessEqual(first["lower"], first["estimate"])
        self.assertGreaterEqual(first["upper"], first["estimate"])
        small = cluster_bootstrap_interval(rows[:29], iterations=50)
        self.assertEqual(small["status"], "insufficient_support")

    def test_all_skip_as_clarify_cannot_pass(self):
        rows = ([{"gold_action": "retrieve", "final_action": "retrieve"}] * 10
                + [{"gold_action": "skip", "final_action": "clarify"}] * 10
                + [{"gold_action": "clarify", "final_action": "clarify"}] * 10)
        metrics = final_action_metrics(rows)
        gates = gate_results(metrics, {
            "retrieve_recall": {"minimum": .95},
            "skip_correct": {"minimum": .90},
            "clarify_recall": {"minimum": .90},
            "nonrag_rag_misfire": {"maximum": .10},
        })
        self.assertTrue(gates["retrieve_recall"]["passed"])
        self.assertTrue(gates["clarify_recall"]["passed"])
        self.assertTrue(gates["nonrag_rag_misfire"]["passed"])
        self.assertFalse(gates["skip_correct"]["passed"])

    def test_manifest_excludes_itself_and_records_symlink_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.json"
            target.write_text(json.dumps({"ok": True}))
            link = root / "final"
            link.symlink_to(target.name)
            output = root / "manifest.json"
            output.write_text("must not hash itself")
            entries = build_freeze_manifest(root, [target, link, output], excluded=[output])
            self.assertEqual([row["path"] for row in entries], ["final", "target.json"])
            linked = entries[0]
            self.assertTrue(linked["is_symlink"])
            self.assertEqual(linked["realpath"], str(target.resolve()))

    def test_frozen_latency_rounding(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 101)), .95), 95)
        self.assertEqual(ceil_to_five(121.1), 125)
        self.assertEqual(ceil_to_five(125), 125)


if __name__ == "__main__":
    unittest.main()
