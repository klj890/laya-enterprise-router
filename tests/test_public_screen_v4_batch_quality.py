"""Static and behavioral gates for the 4B public batch quality run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import public_screen_v4_batch_quality as quality
from enterprise_router.public_benchmark_protocol import read_rows


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
EVIDENCE = ROOT / "reports/evidence/public-screen-v4-batch8-4b-feasibility-v1"
PLAN = ROOT / "data/candidate-router-v1/public-screen-v4-batch-quality-4b/plan.json"


class BatchQualityTests(unittest.TestCase):
    def test_frozen_plan_binds_120_original_requests(self):
        plan = json.loads(PLAN.read_text())
        quality.validate_plan(plan, DATASET, EVIDENCE)
        original = read_rows(DATASET / "requests.jsonl")
        self.assertEqual([row["request_id"] for row in plan["requests"]],
                         [row["request_id"] for row in original])
        self.assertEqual(sorted(i for g in plan["groups"] for i in g["sequence_indices"]),
                         list(range(120)))
        self.assertTrue(all(g["deadline_seconds"] <= 300 for g in plan["groups"]))
        self.assertFalse(plan["generation"]["ignore_eos"])
        self.assertEqual(plan["generation"]["min_tokens"], 0)
        self.assertFalse(plan["economic_evaluable"])

    def test_evidence_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            for name in ("plan.json", "feasibility.json"):
                (target / name).write_bytes((EVIDENCE / name).read_bytes())
            run = json.loads((target / "feasibility.json").read_text())
            run["measurements"][1]["wall_seconds"] *= 2
            (target / "feasibility.json").write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                quality.prerequisite(target, DATASET)

    def test_strict_scorer_error_is_not_semantic_failure(self):
        plan = json.loads(PLAN.read_text())
        group = plan["groups"][0]
        requests = read_rows(DATASET / "requests.jsonl")
        verifiers = read_rows(DATASET / "verifiers.jsonl")
        results = [{"sequence_index": i, "request_id": requests[i]["request_id"],
                    "input_tokens": 10, "output_tokens": 5,
                    "finish_reason": "stop", "response": "answer"}
                   for i in group["sequence_indices"]]
        payload = {"index": 0, "wall_seconds": 1.0, "results": results}
        with patch.object(quality, "score_response", return_value={"pass": False,
                           "failure_type": "scorer_error", "scorer_error": "RuntimeError"}):
            with self.assertRaisesRegex(ValueError, "strict scorer error"):
                quality._score_batch(payload, group, requests, verifiers,
                                     plan["requests"], DATASET)

    def test_truncation_is_not_strict_mismatch(self):
        plan = json.loads(PLAN.read_text())
        group = plan["groups"][0]
        requests = read_rows(DATASET / "requests.jsonl")
        verifiers = read_rows(DATASET / "verifiers.jsonl")
        results = [{"sequence_index": i, "request_id": requests[i]["request_id"],
                    "input_tokens": 10, "output_tokens": 5,
                    "finish_reason": "length", "response": "answer"}
                   for i in group["sequence_indices"]]
        payload = {"index": 0, "wall_seconds": 1.0, "results": results}
        scored = quality._score_batch(payload, group, requests, verifiers,
                                      plan["requests"], DATASET)
        self.assertTrue(all(row["truncated"] and row["failure_type"] == "truncation"
                            for row in scored))


if __name__ == "__main__":
    unittest.main()
