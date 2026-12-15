import math
import subprocess
import sys
import unittest

import torch

from enterprise_router.dataset_v4 import build_family
from enterprise_router.protocol import final_action_metrics
from enterprise_router.thesis_calibration import (
    cross_fitted_calibration, fold_roles, probability_metrics,
)


def calibration_rows():
    return [row for index in range(12) for row in build_family("technical", index, "calibration")]


class ThesisCalibrationTests(unittest.TestCase):
    def test_all_abstain_is_not_safe_success(self):
        rows = [{"gold_action": "retrieve", "final_action": "abstain", "unfinished": True}]
        self.assertEqual(final_action_metrics(rows)["unfinished_rate"]["estimate"], 1.0)
        self.assertEqual(final_action_metrics(rows)["retrieve_recall"]["estimate"], 0.0)

    def test_probability_metrics_are_computed(self):
        result = probability_metrics([[.8, .1, .1]], [0])
        self.assertAlmostEqual(result["nll"], -math.log(.8))
        self.assertAlmostEqual(result["multiclass_brier"], .06)
        self.assertAlmostEqual(result["top_label_ece"], .2)
        self.assertEqual(sum(row["count"] for row in result["reliability_nonempty_bins"]), 1)

    def test_invalid_probabilities_are_rejected(self):
        for probabilities in ([[.5, .5, .5]], [[-.1, .5, .6]], [[.8, .1]]):
            with self.assertRaises(ValueError):
                probability_metrics(probabilities, [0])
        with self.assertRaises(ValueError):
            probability_metrics([[.8, .1, .1]], [3])

    def test_temperature_policy_and_scoring_families_are_disjoint(self):
        roles = fold_roles(calibration_rows())
        for role in roles:
            temperature = set(role["temperature_families"])
            policy = set(role["policy_families"])
            scoring = set(role["scoring_families"])
            self.assertFalse(temperature & policy)
            self.assertFalse(temperature & scoring)
            self.assertFalse(policy & scoring)
            for families in (temperature, policy, scoring):
                self.assertTrue(families)
            self.assertEqual(set(role["scoring_labels"]), {"retrieve", "skip", "clarify"})

    def test_development_calibration_script_exposes_cli(self):
        completed = subprocess.run([sys.executable, "scripts/run_thesis_development_calibration.py", "--help"],
                                   check=False, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--checkpoint", completed.stdout)

    def test_cross_fitted_output_is_development_only(self):
        rows = calibration_rows()
        labels = torch.tensor([["retrieve", "skip", "clarify"].index(row["gold_action"]) for row in rows])
        logits = torch.nn.functional.one_hot(labels, num_classes=3).float() * 4 + .05
        result = cross_fitted_calibration(logits, rows)
        self.assertEqual(result["status"], "development_only")
        self.assertFalse(result["final_deployment_policy"])
        self.assertEqual(result["rows"], len(rows))
        self.assertIn("nll", result["raw_probabilities"])
        self.assertIn("nll", result["cross_fitted_temperature"])
        self.assertIn("cross_fitted_scaled_thresholds", result)
        self.assertFalse(result["test_used"])


if __name__ == "__main__":
    unittest.main()
