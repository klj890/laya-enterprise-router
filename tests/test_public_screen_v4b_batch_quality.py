"""Regression for Transformers 5.17 BatchEncoding-shaped chat template output."""
import json
from pathlib import Path
import unittest

from enterprise_router import public_screen_v4_batch_quality as v4
from enterprise_router import public_screen_v4b_batch_quality as v4b


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
EVIDENCE = ROOT / "reports/evidence/public-screen-v4-batch8-4b-feasibility-v1"
PLAN = ROOT / "data/candidate-router-v1/public-screen-v4b-batch-quality-4b/plan.json"


class BatchEncodingRegression(unittest.TestCase):
    def test_extracts_actual_ids_not_mapping_length(self):
        encoded = {"input_ids": [151644, 872, 198, 42, 151645],
                   "attention_mask": [1, 1, 1, 1, 1]}
        self.assertEqual(len(encoded), 2)  # The failed v4 runner counted this.
        with self.assertRaises(ValueError):
            v4b.token_ids(encoded)
        self.assertEqual(v4b.token_ids(encoded["input_ids"]),
                         [151644, 872, 198, 42, 151645])

    def test_rejects_invalid_ids_and_oversize(self):
        for value in ([], ["1"], [1.0], [1] * 4097, {"attention_mask": [1]}):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(ValueError):
                    v4b.token_ids(value)

    def test_frozen_v4b_plan_preserves_v4_failed_plan(self):
        plan = json.loads(PLAN.read_text())
        v4b.validate_plan(plan, DATASET, EVIDENCE)
        self.assertEqual(plan["version"], v4b.VERSION)
        self.assertEqual(plan["request_count"], 120)
        self.assertEqual(len(plan["requests"]), 120)
        old = json.loads((ROOT / "data/candidate-router-v1/public-screen-v4-batch-quality-4b/plan.json").read_text())
        self.assertNotEqual(plan["code_hashes"], old["code_hashes"])
        self.assertEqual(plan["prerequisite_evidence_hashes"], old["prerequisite_evidence_hashes"])

    def test_child_target_binding_and_restore(self):
        original = v4._worker, v4.validate_plan, v4.VERSION
        with v4b._versioned_execution():
            self.assertIs(v4._worker, v4b._worker)
            self.assertIs(v4.validate_plan, v4b.validate_plan)
            self.assertEqual(v4.VERSION, v4b.VERSION)
        self.assertEqual((v4._worker, v4.validate_plan, v4.VERSION), original)


if __name__ == "__main__":
    unittest.main()
