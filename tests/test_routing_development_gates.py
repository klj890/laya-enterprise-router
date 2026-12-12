from copy import deepcopy
import unittest

from enterprise_router.runtime import LABELS
from scripts.audit_routing_development_gates import audit


def fixtures():
    artifacts = dict.fromkeys(("model.safetensors", "schema.json", "rl_agent_config.json", "encoder/config.json",
                               "tokenizer/tokenizer.json"), "a" * 64)
    short_ref = [{"id": f"short-{i}", "label": LABELS[i % 3]} for i in range(240)]
    short = {
        "split": "validation",
        "results": [{"model": "/old/local/run-1", "checkpoint_artifacts_sha256": artifacts, "truncated_rows": 0,
                     "predictions": [{"id": row["id"], "gold": row["label"], "raw_action": row["label"]} for row in short_ref]}],
    }
    long_ref, rows = [], []
    completion = {"all": {"correct": 80, "total": 80, "p95_ms": 20.0}}
    for size, count in ((2, 27), (4, 27), (8, 26)):
        completion[str(size)] = {"correct": count, "total": count, "p95_ms": 20.0}
        for i in range(count):
            name = f"long-{size}-{i}"
            gold = LABELS[i % 3]
            tasks = [{"subtask_id": f"subtask-{j}", "gold_action": gold} for j in range(size)]
            long_ref.append({"id": name, "gold_subtask_count": size, "scenario_family_id": name,
                             "target_token_bucket": 512, "summary_action": gold, "subtasks": tasks})
            rows.append({"id": name, "task_count": size, "scenario_family_id": name, "token_bucket": 512,
                         "gold_action": gold, "final_action": gold, "extra_tasks": 0, "elapsed_ms": 20.0,
                         "complete": True, "unfinished": False, "fallback_used": False,
                         "tasks": [{**task, "structure_matched": True, "final_action": gold, "fallback_used": False}
                                   for task in tasks]})
    long = {
        "checkpoint": "/elsewhere/run-1", "checkpoint_artifacts_sha256": dict(artifacts),
        "data_split": "validation", "rows": 80, "smoke": False, "policy": "raw",
        "runs": {"8": {"requests": rows, "complete_requests": completion}},
    }
    return short, long, short_ref, long_ref


class RoutingDevelopmentGateTests(unittest.TestCase):
    def test_identity_is_required_even_when_all_metrics_pass(self):
        short, long, short_ref, long_ref = fixtures()
        report = audit(short, long, short_ref, long_ref)
        self.assertTrue(report["raw_quality_and_artifact_identity_passed"])
        del long["checkpoint_artifacts_sha256"]
        report = audit(short, long, short_ref, long_ref)
        self.assertTrue(report["raw_validation_quality_passed"])
        self.assertFalse(report["raw_quality_and_artifact_identity_passed"])

    def test_same_basename_does_not_hide_tokenizer_mismatch(self):
        short, long, short_ref, long_ref = fixtures()
        long["checkpoint_artifacts_sha256"]["tokenizer/tokenizer.json"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint artifact hashes differ"):
            audit(short, long, short_ref, long_ref)

    def test_rejects_renamed_requests_changed_labels_and_reported_latency_drift(self):
        original = fixtures()
        for field, value, match in (
            ("short_id", "unrelated", "Short request IDs"),
            ("short_gold", "skip", "Invalid raw short prediction"),
            ("long_gold", "skip", "Invalid raw subtask evidence"),
            ("p95", 1.0, "Reported P95"),
        ):
            with self.subTest(field=field):
                short, long, short_ref, long_ref = deepcopy(original)
                if field in ("short_id", "short_gold"):
                    short["results"][-1]["predictions"][0][field.removeprefix("short_")] = value
                elif field == "long_gold":
                    long["runs"]["8"]["requests"][0]["tasks"][0]["gold_action"] = value
                else:
                    long["runs"]["8"]["complete_requests"]["2"]["p95_ms"] = value
                with self.assertRaisesRegex(ValueError, match):
                    audit(short, long, short_ref, long_ref)
