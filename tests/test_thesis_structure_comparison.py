import math
import tempfile
import unittest
from pathlib import Path

import torch

from enterprise_router.dataset_v4 import build_family
from enterprise_router.factorized import factorized_probabilities
from scripts.run_thesis_structure_comparison import (
    ensure_new_output, structure_plan, summarize_structure_runs,
)


SHARED_KEYS = ("data_dir", "epochs", "batch_size", "accumulation", "max_len", "lr")


def make_record(experiment, seed, nll, wrong=0):
    predictions = []
    for index in range(30):
        for row in build_family("technical", index, "validation"):
            predicted = row["gold_action"]
            if row["counterfactual_role"] == "history_retrieve" and index < wrong:
                predicted = "skip"
            predictions.append({**row, "predicted_action": predicted})
    return {
        "experiment": experiment,
        "seed": seed,
        "status": "completed",
        "checkpoint": f"checkpoints/thesis-v4-{experiment.lower()}-seed{seed}",
        "best_validation_nll": nll,
        "test_used": False,
        "validation_predictions": predictions,
    }


class ThesisStructureComparisonTests(unittest.TestCase):
    def test_e1_e2_share_budget_and_data(self):
        plan = structure_plan("data-v4", "checkpoints", (42, 17, 73))
        self.assertEqual(len(plan), 6)
        for seed in (42, 17, 73):
            pair = [row for row in plan if row["seed"] == seed]
            self.assertEqual({row["experiment"] for row in pair}, {"E1", "E2"})
            budgets = [{key: row["training_arguments"][key] for key in SHARED_KEYS} for row in pair]
            self.assertEqual(budgets[0], budgets[1])

    def test_duplicate_seed_and_output_reuse_are_rejected(self):
        with self.assertRaises(ValueError):
            structure_plan("data-v4", "checkpoints", (42, 42))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "V4-STRUCTURE"
            target.mkdir()
            with self.assertRaises(FileExistsError):
                ensure_new_output(target)

    def test_factorized_probability_order_is_fixed(self):
        probabilities = factorized_probabilities(torch.tensor([0.0]), torch.tensor([0.0]))[0].tolist()
        self.assertEqual(probabilities, [0.25, 0.25, 0.5])

    def test_summary_selects_on_validation_and_reports_counterfactuals(self):
        records = []
        for seed in (42, 17, 73):
            records.append(make_record("E1", seed, .5, wrong=0))
            records.append(make_record("E2", seed, .8, wrong=1))
        summary = summarize_structure_runs(records)
        self.assertEqual(summary["selection"]["selected_experiment"], "E1")
        self.assertEqual(summary["selection"]["unfreeze_source"]["experiment"], "E1")
        self.assertEqual(summary["selection"]["unfreeze_source"]["seed"], 42)
        self.assertAlmostEqual(summary["by_experiment"]["E1"]["mean_validation_nll"], .5)
        self.assertAlmostEqual(summary["by_experiment"]["E2"]["mean_validation_nll"], .8)
        self.assertEqual(summary["by_experiment"]["E1"]["mean_accuracy"], 1.0)
        self.assertLess(summary["by_experiment"]["E2"]["mean_accuracy"], 1.0)
        self.assertIn("paired_accuracy_e2_minus_e1", summary)
        self.assertFalse(summary["test_used"])

    def test_missing_or_duplicate_seed_is_rejected(self):
        records = [make_record("E1", seed, .5) for seed in (42, 17, 73)]
        records += [make_record("E2", seed, .8) for seed in (42, 17)]
        with self.assertRaisesRegex(ValueError, "seed"):
            summarize_structure_runs(records)
        records.append(make_record("E2", 17, .8))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_structure_runs(records)

    def test_nonfinite_nll_and_test_use_are_rejected(self):
        record = make_record("E1", 42, math.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize_structure_runs([record])
        record = make_record("E1", 42, .5)
        record["test_used"] = True
        with self.assertRaisesRegex(ValueError, "test"):
            summarize_structure_runs([record])


if __name__ == "__main__":
    unittest.main()
