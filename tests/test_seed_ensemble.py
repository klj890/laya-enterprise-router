import json
import math
import unittest
from pathlib import Path

from enterprise_router.seed_ensemble import majority_actions, mean_probabilities, seed_accuracy


class SeedEnsembleTests(unittest.TestCase):
    def test_majority_and_retrieve_tie_break_are_fixed(self):
        rows = [["skip", "clarify", "skip"], ["skip", "clarify", "retrieve"]]
        self.assertEqual(majority_actions(rows), ["skip", "retrieve"])

    def test_mean_probabilities_does_not_use_gold_action(self):
        result = mean_probabilities([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]])
        self.assertEqual(result, [[1 / 3, 1 / 3, 1 / 3]])

    def test_invalid_ensemble_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            majority_actions([])
        with self.assertRaises(ValueError):
            majority_actions([["skip", "skip"]])
        with self.assertRaises(ValueError):
            majority_actions([["skip", "unknown", "retrieve"]])
        with self.assertRaises(ValueError):
            mean_probabilities([])
        with self.assertRaises(ValueError):
            mean_probabilities([[[1, 0, 0], [0, 1, 0]]])
        with self.assertRaises(ValueError):
            mean_probabilities([[[.5, .5, 0], [.2, .2, .2], [0, 0, 1]]])
        with self.assertRaises(ValueError):
            mean_probabilities([[[1, 0, 0], [0, 1, 0], [math.nan, 0, 1]]])

    def test_validation_rejects_shuffled_or_mismatched_seed_rows(self):
        from scripts.run_thesis_ensemble_evaluation import seed_actions_and_gold
        rows = [
            [{"id": "a", "gold_action": "retrieve", "predicted_action": "retrieve"},
             {"id": "b", "gold_action": "skip", "predicted_action": "skip"}],
            [{"id": "b", "gold_action": "skip", "predicted_action": "skip"},
             {"id": "a", "gold_action": "retrieve", "predicted_action": "retrieve"}],
            [{"id": "a", "gold_action": "retrieve", "predicted_action": "retrieve"},
             {"id": "b", "gold_action": "skip", "predicted_action": "skip"}],
        ]
        with self.assertRaisesRegex(ValueError, "order|ID|id"):
            seed_actions_and_gold(rows)
        rows[1] = [dict(rows[1][0], id="different"), rows[1][1]]
        with self.assertRaisesRegex(ValueError, "ID|id"):
            seed_actions_and_gold(rows)

    def test_validation_summary_includes_single_and_ensemble(self):
        from scripts.run_thesis_ensemble_evaluation import _validation_summary
        e2 = _validation_summary("E2")
        unfrozen = _validation_summary("E3_unfrozen")
        self.assertEqual(e2["rows"], 320)
        self.assertAlmostEqual(e2["ensemble_accuracy"], 173 / 320)
        self.assertAlmostEqual(unfrozen["ensemble_accuracy"], 198 / 320)
        self.assertGreaterEqual(e2["single"]["best_accuracy"], e2["single"]["mean_accuracy"])

    def test_validation_majority_reproduction(self):
        for experiment, prefix, expected in (
            ("V4-STRUCTURE-V3", "e2", 173),
            ("V4-UNFREEZE-V3", "e3_unfrozen", 198),
        ):
            rows = []
            for seed in (42, 17, 73):
                path = Path(f"reports/thesis-experiments/{experiment}/runs/{prefix}-seed{seed}-predictions.jsonl")
                rows.append([json.loads(line) for line in path.read_text().splitlines()])
            predictions = [[row["predicted_action"] for row in seed] for seed in rows]
            ensemble = majority_actions(list(zip(*predictions)))
            gold = [row["gold_action"] for row in rows[0]]
            self.assertEqual(sum(action == label for action, label in zip(ensemble, gold)), expected)
            stats = seed_accuracy(predictions, gold)
            self.assertIn("mean_accuracy", stats)
            self.assertIn("best_accuracy", stats)
            self.assertEqual(len(stats["per_seed"]), 3)


if __name__ == "__main__":
    unittest.main()
