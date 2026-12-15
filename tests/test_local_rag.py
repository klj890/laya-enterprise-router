import subprocess
import sys
import unittest

from enterprise_router.local_rag import render_answer, retrieve_evidence
from scripts.run_thesis_rag_evaluation import evaluate_arm


AS_OF = "2026-12-14"


def make_document(**overrides):
    document = {
        "document_id": "doc-current",
        "domain": "technical",
        "title": "虚构容量规则",
        "content": "虚构现行规则：最低容量为 24 GiB。",
        "valid_from": "2026-01-01",
        "valid_to": None,
        "answer_value": "24 GiB",
        "version_chain_id": "capacity-v1",
    }
    document.update(overrides)
    return document


def make_request(**overrides):
    request = {
        "id": "request-1",
        "scenario_family_id": "family-1",
        "gold_action": "retrieve",
        "expected_execution": "retrieve",
        "state": [{"role": "user", "content": "最低容量是多少？"}],
        "evidence_document_ids": ["doc-current"],
        "reference_answer": "24 GiB",
        "clarifying_question": "请确认要处理哪个对象？",
        "direct_answer": "当前容量为 24 GiB。",
        "tool_status": "ok",
    }
    request.update(overrides)
    return request


class LocalRagTests(unittest.TestCase):
    def test_expired_document_does_not_complete_answer(self):
        request = make_request(evidence_document_ids=["expired"])
        expired = make_document(document_id="expired", valid_to="2020-12-31")
        result = render_answer("retrieve", request, [expired], as_of=AS_OF)
        self.assertEqual(result["status"], "unfinished")
        self.assertFalse(result["citation_supported"])

    def test_valid_evidence_produces_a_cited_answer(self):
        result = render_answer("retrieve", make_request(), [make_document()], as_of=AS_OF)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["citation_supported"])
        self.assertIn("24 GiB", result["answer"])
        self.assertEqual(result["citations"], ["doc-current"])
        self.assertEqual(result["generator_type"], "deterministic_evidence_renderer")
        self.assertEqual(result["rag_dispatch_count"], 1)

    def test_empty_or_wrong_evidence_remains_unfinished(self):
        self.assertEqual(render_answer("retrieve", make_request(), [], as_of=AS_OF)["status"], "unfinished")
        wrong = make_document(document_id="other")
        self.assertEqual(render_answer("retrieve", make_request(), [wrong], as_of=AS_OF)["status"], "unfinished")

    def test_direct_skip_never_dispatches_retrieval(self):
        result = render_answer("skip", make_request(gold_action="skip", expected_execution="direct"), [], as_of=AS_OF)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["rag_dispatch_count"], 0)
        self.assertEqual(result["answer"], "当前容量为 24 GiB。")

    def test_tool_failure_and_clarification_have_distinct_semantics(self):
        failed = render_answer("skip", make_request(gold_action="skip", expected_execution="live_tool", tool_status="failed"), [], as_of=AS_OF)
        self.assertEqual(failed["status"], "unfinished")
        clarified = render_answer("clarify", make_request(gold_action="clarify", expected_execution="clarify"), [], as_of=AS_OF)
        self.assertEqual(clarified["status"], "completed")
        self.assertIn("哪个", clarified["answer"])
        self.assertEqual(clarified["rag_dispatch_count"], 0)

    def test_empty_index_returns_empty_and_invalid_k_is_rejected(self):
        self.assertEqual(retrieve_evidence("query", [], None, None), [])
        with self.assertRaises(ValueError):
            retrieve_evidence("query", [make_document()], None, None, k=0)

    def test_duplicate_document_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            retrieve_evidence("query", [make_document(), make_document()], None, None)

    def test_arm_metrics_separate_action_retrieval_and_completion(self):
        requests = [
            make_request(),
            make_request(id="request-2", scenario_family_id="family-2", gold_action="skip", expected_execution="direct"),
            make_request(id="request-3", scenario_family_id="family-3", gold_action="clarify", expected_execution="clarify"),
        ]
        evidence = {"request-1": [make_document()], "request-2": [], "request-3": []}
        metrics, details = evaluate_arm(requests, ["retrieve", "skip", "clarify"], evidence)
        self.assertEqual(metrics["action_accuracy"], 1.0)
        self.assertEqual(metrics["task_completion_rate"], 1.0)
        self.assertEqual(metrics["answer_correct_rate"], 1.0)
        self.assertEqual(metrics["retrieval_recall_at_1"], 1.0)
        self.assertEqual(metrics["actual_rag_calls"], 1)
        self.assertEqual(len(details), 3)

    def test_correct_route_with_wrong_evidence_is_not_completed(self):
        request = make_request()
        metrics, _ = evaluate_arm([request], ["retrieve"], {"request-1": [make_document(document_id="wrong")]})
        self.assertEqual(metrics["action_accuracy"], 1.0)
        self.assertEqual(metrics["task_completion_rate"], 0.0)
        self.assertEqual(metrics["retrieval_recall_at_1"], 0.0)
        self.assertEqual(metrics["answer_correct_rate"], 0.0)

    def test_skip_action_has_zero_actual_retrieval_recall(self):
        request = make_request()
        metrics, _ = evaluate_arm([request], ["skip"], {"request-1": [make_document()]})
        self.assertEqual(metrics["actual_rag_calls"], 0)
        self.assertEqual(metrics["retrieval_recall_at_1"], 0.0)
        self.assertEqual(metrics["retrieval_recall_at_3"], 0.0)

    def test_smoke_script_exposes_cli(self):
        completed = subprocess.run([sys.executable, "scripts/smoke_thesis_local_rag.py", "--help"],
                                   check=False, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--semantic-model", completed.stdout)


if __name__ == "__main__":
    unittest.main()
