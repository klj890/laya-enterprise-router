import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_thesis_retrieval_comparison import (
    METHODS, iter_method_arms, load_saved_actions, metrics_only, summarize_methods,
)
from scripts.run_thesis_rag_evaluation import evaluate_arm


class ThesisRetrievalComparisonTests(unittest.TestCase):
    def test_saved_actions_preserve_all_six_arms_and_rows(self):
        actions = load_saved_actions(Path("reports/thesis-experiments/RAG-E2E-V4/runs"))
        self.assertEqual(set(actions), {"always_retrieve", "always_skip", "oracle", "run3", "structure", "unfreeze"})
        self.assertTrue(all(len(rows) == 192 for rows in actions.values()))
        self.assertEqual(METHODS, ("dense", "valid_dense", "lexical", "hybrid"))

    def test_missing_or_duplicate_action_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oracle.jsonl"
            path.write_text('{"id":"a","predicted_action":"retrieve"}\n')
            with self.assertRaisesRegex(ValueError, "192|missing|rows"):
                load_saved_actions(Path(directory))
        with tempfile.TemporaryDirectory() as directory:
            for arm in ("always_retrieve", "always_skip", "run3", "structure", "unfreeze"):
                with (Path(directory) / f"{arm}.jsonl").open("w") as stream:
                    for index in range(192):
                        stream.write(json.dumps({"id": f"request-{index}", "predicted_action": "retrieve"}) + "\n")
            path = Path(directory) / "oracle.jsonl"
            path.write_text('{"id":"a","predicted_action":"retrieve"}\n' * 192)
            with self.assertRaisesRegex(ValueError, "Duplicate|duplicate"):
                load_saved_actions(Path(directory))

    def test_shuffled_action_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for arm in ("always_retrieve", "always_skip", "oracle", "run3", "structure", "unfreeze"):
                source = Path(f"reports/thesis-experiments/RAG-E2E-V4/runs/{arm}.jsonl")
                (Path(directory) / f"{arm}.jsonl").write_text("\n".join(reversed(source.read_text().splitlines())) + "\n")
            requests = [json.loads(line) for line in Path("data-thesis-rag/evaluation.jsonl").read_text().splitlines()]
            with self.assertRaisesRegex(ValueError, "order|ID|id"):
                load_saved_actions(Path(directory), requests)

    def test_existing_oracle_recall_and_zero_call_latency_contract(self):
        requests = [json.loads(line) for line in Path("data-thesis-rag/evaluation.jsonl").read_text().splitlines()]
        saved = [json.loads(line) for line in Path("reports/thesis-experiments/RAG-E2E-V4/runs/oracle.jsonl").read_text().splitlines()]
        actions = [row["predicted_action"] for row in saved]
        evidence = {row["id"]: [{"document_id": value} for value in row["evidence_document_ids"]] for row in saved}
        metrics, _ = evaluate_arm(requests, actions, evidence)
        self.assertEqual(metrics["retrieval_recall_at_3"], 2 / 64)
        empty = {row["id"]: [] for row in requests}
        metrics, _ = evaluate_arm(requests, ["skip"] * 192, empty)
        self.assertEqual(metrics["actual_rag_calls"], 0)
        self.assertEqual(metrics["retrieval_recall_at_3"], 0)

    def test_metrics_only_preserves_nested_arm_metrics(self):
        nested = {
            "dense": {
                "arms": {
                    "oracle": {
                        "metrics": {"answer_correct_rate": .5},
                        "details": [{"id": "x"}],
                    }
                }
            }
        }
        self.assertEqual(metrics_only(nested), {"dense": {"arms": {"oracle": {"metrics": {"answer_correct_rate": .5}}}}})
        rows = list(iter_method_arms(nested))
        self.assertEqual(rows, [("dense", "oracle", nested["dense"]["arms"]["oracle"])])
        self.assertEqual(rows[0][2]["details"], [{"id": "x"}])

    def test_summary_reports_signed_family_effect(self):
        result = {"methods": {}}
        for method, hits in (("dense", [0, 0]), ("hybrid", [1, 0])):
            details = []
            for index, hit in enumerate(hits):
                details.append({
                    "id": f"request-{index}", "scenario_family_id": f"family-{index}", "gold_action": "retrieve",
                    "predicted_action": "retrieve", "evidence_document_ids": ["hit"] if hit else [],
                })
            result["methods"][method] = {"arms": {"oracle": {"details": details}}}
        summary = summarize_methods(result)
        effect = summary["hybrid"]["oracle_recall3_delta_vs_dense"]
        self.assertEqual(effect["estimate"], .5)
        self.assertEqual(effect["method"], "scenario_family_cluster_bootstrap_linear")


if __name__ == "__main__":
    unittest.main()
