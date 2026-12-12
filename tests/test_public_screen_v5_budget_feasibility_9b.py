"""Versioned 9B budget-only gate and 4B admission checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import public_screen_v5_budget_feasibility_9b as v5


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
PLAN = ROOT / "data/candidate-router-v1/public-screen-v5-budget-feasibility-9b/plan.json"


class NineBudgetTests(unittest.TestCase):
    def test_frozen_plan_and_real_4b_admission(self):
        plan = json.loads(PLAN.read_text())
        v5.validate_plan(plan, DATASET, FOUR)
        self.assertEqual(plan["candidate"], "9b")
        self.assertEqual(plan["model_revision"],
                         "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
        self.assertEqual(len(plan["groups"]), 15)
        self.assertEqual(sum(g["max_new_tokens"] for g in plan["groups"]), 9728)
        self.assertEqual(plan["prerequisite_4b_admission"]["pass"], 67)
        self.assertEqual(plan["prerequisite_4b_admission"]["strict_mismatch"], 31)
        self.assertEqual(plan["prerequisite_4b_admission"]["truncation"], 22)
        self.assertFalse(plan["quality_execution"])
        self.assertFalse(plan["input_audit"]["v4_length_audit_valid"])
        self.assertEqual(plan["engine"]["VLLM_USE_FLASHINFER_SAMPLER"], "0")

    def test_truncation_does_not_admit_9b(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name in ("plan.json", "run.json", "outcomes.jsonl"):
                (directory / name).write_text("{}\n")
            rows = [{"pass": True, "failure_type": None, "source_id": "ifeval",
                     "status": "succeeded", "scorer_error": None} for _ in range(67)]
            rows += [{"pass": False, "failure_type": "truncation", "source_id": "bbh",
                      "status": "succeeded", "scorer_error": None} for _ in range(53)]
            with patch.object(v5.v4b, "load_evidence", return_value=({"version": "v4b"}, rows)):
                with self.assertRaisesRegex(ValueError, "admission failed"):
                    v5.prerequisite(directory, DATASET)

    def test_token_shape_and_probe_gate(self):
        self.assertEqual(v5.token_ids([1, 2, 3]), [1, 2, 3])
        for value in ({"input_ids": [1, 2]}, [], ["1"], [1] * 4097):
            with self.assertRaises(ValueError):
                v5.token_ids(value)
        row = lambda index, wall: {"index": index, "status": "succeeded", "batch_size": 8,
                                   "input_tokens_per_sequence": v5.v4.PROBES[index][0],
                                   "output_tokens_per_sequence": v5.v4.PROBES[index][1],
                                   "finish_reasons": ["length"] * 8, "wall_seconds": wall}
        self.assertTrue(v5.v4.budget_gate([row(0, 2), row(1, 10), row(2, 40)], 100)["execution_ready"])
        self.assertGreater(v5.v4.budget_gate([row(0, 2), row(1, 40)], 100, early=True)
                           ["predicted_model_seconds"], 900)


if __name__ == "__main__":
    unittest.main()
