import unittest

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.replay_metrics import long_replay_intervals, measure_replay, summarize_replays


def task(key, action, query=None, dependencies=()):
    return {"subtask_id": key, "action": action, "retrieval_query": query, "dependencies": dependencies}


def reference(key, action, mode):
    return {"subtask_id": key, "gold_action": action, "expected_execution": mode}


def complete(row, source, parents):
    return {"status": "completed", "result": source}


class ReplayMetricsTests(unittest.TestCase):
    def test_observed_retrieval_and_external_verification_are_required(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "source"), task("2", "retrieve", "source"), task("3", "clarify"),
        ]}
        result = replay_dispatch(plan, lambda query: "fixture", complete=complete, include_trace=True)
        gold = (reference("1", "retrieve", "retrieve"), reference("2", "retrieve", "retrieve"),
                reference("3", "clarify", "clarify"))
        measured = summarize_replays([measure_replay(gold, plan, result, {"1": True})])
        self.assertEqual(measured["recommendations"]["retrieve_recall"]["numerator"], 2)
        actual = measured["executions"]
        self.assertEqual(actual["unique_retrieval_calls"], 1)
        self.assertEqual(actual["subtasks_using_retrieval_calls"], 2)
        self.assertEqual(actual["required_retrieval_verified_correct"]["numerator"], 1)
        self.assertEqual(actual["unknown_completed_outputs"], 1)
        self.assertEqual(actual["clarify_correct"]["numerator"], 1)
        self.assertEqual(measured["exact_request_outcomes"]["numerator"], 0)
        with self.assertRaisesRegex(ValueError, "completion callback"):
            measure_replay(gold, plan, result, {"3": True})

    def test_rejects_trace_counts_that_cannot_be_replayed(self):
        plan = {"status": "classified_structural_only", "tasks": [task("1", "retrieve", "a")]}
        result = replay_dispatch(plan, lambda query: query, include_trace=True)
        gold = [reference("1", "retrieve", "retrieve")]
        with self.assertRaisesRegex(ValueError, "counts do not match"):
            measure_replay(gold, plan, {**result, "rag_dispatch_count": 2}, {})

    def test_counts_attempts_once_for_shared_retrieval(self):
        plan = {"status": "classified_structural_only", "tasks": [task("1", "retrieve", "ref"), task("2", "retrieve", "ref")]}
        attempts = []

        def retrieve(query):
            attempts.append(query)
            if len(attempts) == 1:
                raise TimeoutError()
            return "fixture"

        result = replay_dispatch(plan, retrieve, include_trace=True, complete=complete, max_retrieval_retries=1)
        gold = [reference(str(index), "retrieve", "retrieve") for index in (1, 2)]
        measured = summarize_replays([measure_replay(gold, plan, result, {"1": True, "2": True})])
        self.assertEqual(measured["executions"]["unique_retrieval_calls"], 1)
        self.assertEqual(measured["executions"]["retrieval_attempts"], 2)
        self.assertEqual(measured["executions"]["retrieval_retries"], 1)
        with self.assertRaisesRegex(ValueError, "attempt count"):
            measure_replay(gold, plan, {**result, "rag_attempt_count": 3}, {})

    def test_missing_reference_task_and_extra_execution_block_exact_credit(self):
        gold = [reference("missing", "skip", "direct")]
        plan = {"status": "classified_structural_only", "tasks": [task("extra", "retrieve", "q")]}
        result = replay_dispatch(plan, lambda query: query, complete=complete, include_trace=True)
        measure = measure_replay(gold, plan, result, {"extra": True})
        self.assertEqual(measure["extra_executed_tasks"], 1)
        self.assertFalse(measure["exact_outcome"])
        self.assertTrue(measure["tasks"][0]["unfinished"])
        executions = summarize_replays([measure])["executions"]
        self.assertEqual(executions["nonrag_retrieval_attempted"]["numerator"], 0)
        self.assertEqual(executions["nonrag_request_retrieval_attempted"]["numerator"], 1)
        self.assertEqual(executions["unbound_retrieval_calls"], 1)

    def test_same_subtask_id_with_changed_scope_cannot_get_credit(self):
        planned = {**task("1", "retrieve", "q"), "source_span": [0, 12]}
        plan = {"status": "classified_structural_only", "tasks": [planned]}
        result = replay_dispatch(plan, lambda query: "fixture", complete=complete, include_trace=True)
        gold = [{**reference("1", "retrieve", "retrieve"), "source_span": [3, 12]}]
        measured = summarize_replays([measure_replay(gold, plan, result, {"1": True})])
        self.assertEqual(measured["executions"]["unmatched_reference_tasks"], 1)
        self.assertEqual(measured["executions"]["required_retrieval_attempted"]["numerator"], 0)
        self.assertEqual(measured["executions"]["required_retrieval_verified_correct"]["numerator"], 0)
        self.assertEqual(measured["executions"]["unique_retrieval_calls"], 1)
        self.assertEqual(measured["executions"]["unbound_retrieval_calls"], 1)

    def test_shared_lookup_can_have_an_unbound_subscriber(self):
        gold = [reference("1", "retrieve", "retrieve")]
        plan = {"status": "classified_structural_only", "tasks": [task("1", "retrieve", "a"), task("extra", "retrieve", "a")]}
        result = replay_dispatch(plan, lambda query: query, include_trace=True, complete=complete)
        observed = measure_replay(gold, plan, result, {"1": True})
        metrics = summarize_replays([observed])["executions"]
        self.assertEqual(metrics["unique_retrieval_calls"], 1)
        self.assertEqual(metrics["unbound_retrieval_calls"], 0)
        self.assertEqual(metrics["unbound_retrieval_links"], 1)
        self.assertEqual(metrics["subtasks_using_retrieval_calls"], 2)
        self.assertEqual(metrics["unfinished_requests"]["numerator"], 1)

    def test_repeated_requests_in_a_family_do_not_replace_independent_support(self):
        gold = [reference("1", "skip", "direct")]
        plan = {"status": "classified_structural_only", "tasks": [task("1", "skip")]}
        result = replay_dispatch(plan, None, include_trace=True, complete=complete, direct_task_ids=("1",))
        observed = measure_replay(gold, plan, result, {"1": True})
        with self.assertRaisesRegex(ValueError, "scenario_family_id"):
            long_replay_intervals([observed])
        intervals = long_replay_intervals([{**observed, "scenario_family_id": "same-family"}] * 31)
        metric = intervals["nonrag_request_retrieval_attempted"]
        self.assertEqual((metric["denominator"], metric["clusters"], metric["status"]), (31, 1, "insufficient_support"))
        self.assertIsNone(metric["upper"])
