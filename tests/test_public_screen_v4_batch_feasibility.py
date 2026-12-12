"""Capacity-only guards for the frozen batch-eight vLLM probe."""
import json
from pathlib import Path
import unittest

from enterprise_router import public_screen_v4_batch_feasibility as v4


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
PLAN = ROOT / "data/candidate-router-v1/public-screen-v4-batch-feasibility/plan.json"


class BatchFeasibilityTests(unittest.TestCase):
    def test_frozen_plan_and_capacity(self):
        plan = json.loads(PLAN.read_text())
        v4.validate_plan(plan, DATASET)
        self.assertEqual(len(plan["requests"]), 120)
        self.assertEqual(len(plan["groups"]), 15)
        self.assertEqual(sum(row["max_new_tokens"] for row in plan["groups"]), 9728)
        self.assertEqual(sorted(i for group in plan["groups"] for i in group["sequence_indices"]),
                         list(range(120)))
        self.assertEqual(plan["engine"]["max_num_seqs"], 8)
        self.assertEqual(plan["engine"]["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        self.assertFalse(plan["quality_execution"])

    def test_group_sort_is_deterministic(self):
        rows = [{"sequence_index": i, "max_new_tokens": cap}
                for i, cap in enumerate([256, 3072, 1024, 1024, 256, 1536, 3072, 256, 256])]
        self.assertEqual(v4.groups(rows)[0]["sequence_indices"], [1, 6, 5, 2, 3, 0, 4, 7])
        self.assertEqual(v4.groups(rows)[1]["sequence_indices"], [8])

    def test_gate_and_conservative_early_rejection(self):
        def row(i, wall):
            n_input, n_output, _ = v4.PROBES[i]
            return {"index": i, "status": "succeeded", "batch_size": 8,
                    "input_tokens_per_sequence": n_input,
                    "output_tokens_per_sequence": n_output,
                    "finish_reasons": ["length"] * 8, "wall_seconds": wall}
        measurements = [row(0, 1), row(1, 10), row(2, 40)]
        for i, item in enumerate(measurements):
            v4.validate_measurement(item, i)
        self.assertTrue(v4.budget_gate(measurements, 100)["execution_ready"])
        self.assertFalse(v4.budget_gate([row(0, 1), row(1, 40)], 100, early=True)["execution_ready"])
        self.assertGreater(v4.budget_gate([row(0, 1), row(1, 40)], 100, early=True)
                           ["predicted_model_seconds"], 900)
        bad = row(1, 10)
        bad["finish_reasons"][2] = "stop"
        with self.assertRaises(ValueError):
            v4.validate_measurement(bad, 1)

    def test_incomplete_or_nonfinite_evidence_rejected(self):
        with self.assertRaises(ValueError):
            v4.budget_gate([], 1)
        with self.assertRaises(ValueError):
            v4.validate_measurement({"index": 0, "wall_seconds": float("nan")}, 0)


if __name__ == "__main__":
    unittest.main()
