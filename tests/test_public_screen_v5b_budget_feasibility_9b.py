"""Necessary-lower-bound early-stop regression for the versioned 9B probe."""
import json
from pathlib import Path
import unittest

from enterprise_router import public_screen_v5b_budget_feasibility_9b as v5b


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
PREVIOUS = ROOT / "reports/evidence/public-screen-v5-batch8-9b-feasibility-v1"
PLAN = ROOT / "data/candidate-router-v1/public-screen-v5b-budget-feasibility-9b/plan.json"


def row(index, wall):
    n_input, n_output, _ = v5b.v5.v4.PROBES[index]
    return {"index": index, "status": "succeeded", "batch_size": 8,
            "input_tokens_per_sequence": n_input,
            "output_tokens_per_sequence": n_output,
            "finish_reasons": ["length"] * 8, "wall_seconds": wall}


class EarlyLowerBoundTests(unittest.TestCase):
    def test_old_plus_90_rejects_but_new_continues(self):
        rows = [row(0, 2), row(1, 12)]
        old = v5b.ORIGINAL_BUDGET_GATE(rows, 96, early=True)
        new = v5b.budget_gate(rows, 96, early=True)
        self.assertGreater(old["predicted_model_seconds"], 900)
        self.assertLessEqual(new["predicted_model_seconds"], 900)
        self.assertEqual(new["budget_gate"], "pending_third_probe")
        self.assertFalse(new["execution_ready"])

    def test_necessary_lower_bound_over_900_stops(self):
        new = v5b.budget_gate([row(0, 2), row(1, 12)], 200, early=True)
        self.assertGreater(new["predicted_model_seconds"], 900)
        self.assertEqual(new["budget_gate"], "early_necessary_infeasible")

    def test_final_slower_1024_probe_rejects(self):
        final = v5b.budget_gate([row(0, 2), row(1, 12), row(2, 80)], 150)
        self.assertFalse(final["execution_ready"])
        self.assertGreater(final["predicted_model_seconds"], 900)
        self.assertEqual(final["budget_gate"], "optimized_infeasible")

    def test_previous_evidence_bound_and_plan_frozen(self):
        plan = json.loads(PLAN.read_text())
        v5b.validate_plan(plan, DATASET, FOUR, PREVIOUS)
        self.assertEqual(plan["version"], v5b.VERSION)
        self.assertEqual(plan["previous_attempt"]["status"], "stopped_early_infeasible")
        self.assertEqual(plan["previous_attempt"]["feasibility_file_sha256"],
                         v5b.PREVIOUS_EVIDENCE_SHA256)
        self.assertTrue(plan["gate_formula"]["early_is_necessary_lower_bound"])

    def test_versioned_binding_restores_parent(self):
        before = (v5b.v5.validate_plan, v5b.v5.VERSION, v5b.v5.v4.budget_gate)
        with v5b._versioned_execution(PREVIOUS):
            self.assertIs(v5b.v5.v4.budget_gate, v5b.budget_gate)
            self.assertEqual(v5b.v5.VERSION, v5b.VERSION)
            v5b.v5.validate_plan(json.loads(PLAN.read_text()), DATASET, FOUR)
        self.assertEqual((v5b.v5.validate_plan, v5b.v5.VERSION,
                          v5b.v5.v4.budget_gate), before)


if __name__ == "__main__":
    unittest.main()
