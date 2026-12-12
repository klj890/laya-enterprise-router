import threading
import unittest
from collections import Counter
from unittest.mock import patch

from enterprise_router.long_dispatch import RetryableRetrievalError, replay_dispatch


def task(key, action, query=None, dependencies=()):
    return {"subtask_id": key, "action": action, "retrieval_query": query, "dependencies": dependencies}


class LongDispatchTests(unittest.TestCase):
    def test_deadline_propagates_through_retries_tools_and_completion(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "lookup"), task("2", "skip", dependencies=("1",)),
        ]}
        calls = []

        def retrieve(query, *, deadline):
            calls.append((query, deadline))
            if len(calls) == 1:
                raise TimeoutError
            return "source"

        def tool(*, deadline):
            calls.append(("tool", deadline))
            return "live"

        def complete(row, source, parents, *, deadline):
            calls.append((row["subtask_id"], deadline))
            return {"status": "completed", "result": [source, *parents.values()]}

        with patch("enterprise_router.long_dispatch.monotonic", return_value=1):
            result = replay_dispatch(plan, retrieve, tool_fixtures={"2": tool}, complete=complete, deadline=10,
                                     max_retrieval_retries=1, include_trace=True)
        self.assertEqual(calls, [("lookup", 10), ("lookup", 10), ("1", 10), ("tool", 10), ("2", 10)])
        self.assertEqual(result["tasks"][1]["result"], ["live", ["source"]])
        self.assertEqual(result["execution_trace"][0]["retrieval_attempt_statuses"], ["timeout", "completed"])

    def test_queued_expired_lookup_is_never_counted_or_retried(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "started"), task("2", "retrieve", "queued"),
            task("3", "retrieve", "started"), task("4", "skip"),
            task("5", "retrieve", "blocked", ("1",)),
        ]}
        started, expired = threading.Event(), threading.Event()
        calls = []

        def retrieve(query, *, deadline):
            calls.append(query)
            started.set()
            if not expired.wait(3):
                raise RuntimeError("test synchronization failed")
            return "late content"

        def tool(*, deadline):
            if not started.wait(3):
                raise RuntimeError("test synchronization failed")
            expired.set()
            return "late live result"

        with patch("enterprise_router.long_dispatch.monotonic", side_effect=lambda: 10 if expired.is_set() else 1):
            result = replay_dispatch(plan, retrieve, tool_fixtures={"4": tool}, deadline=10, max_concurrency=1,
                                     max_retrieval_retries=2, include_trace=True)
        self.assertEqual(calls, ["started"])
        self.assertEqual((result["rag_dispatch_count"], result["rag_attempt_count"], result["tool_dispatch_count"]),
                         (1, 1, 1))
        self.assertEqual([row["retrieval_call_id"] for row in result["execution_trace"]], [1, None, 1, None, None])
        self.assertEqual([row["status"] for row in result["tasks"]], ["timeout"] * 4 + ["dependency_blocked"])
        self.assertTrue(all("result" not in row for row in result["tasks"]))

    def test_late_completion_cannot_authorize_a_child_and_prior_output_is_preserved(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "skip"), task("2", "skip"), task("3", "skip"),
            task("4", "skip", dependencies=("2",)), task("5", "skip", dependencies=("1",)),
        ]}
        now = 1

        def complete(row, source, parents, *, deadline):
            nonlocal now
            if row["subtask_id"] == "2":
                now = deadline
            return {"status": "completed", "result": row["subtask_id"]}

        with patch("enterprise_router.long_dispatch.monotonic", side_effect=lambda: now):
            result = replay_dispatch(plan, None, complete=complete, direct_task_ids=("1", "2", "3", "4", "5"),
                                     deadline=10, include_trace=True)
        rows = result["tasks"]
        self.assertEqual([row["status"] for row in rows],
                         ["completed", "timeout", "timeout", "dependency_blocked", "timeout"])
        self.assertEqual(rows[0]["result"], "1")
        self.assertEqual([(row["stage"], row["reason"]) for row in (rows[1], rows[2], rows[4])],
                         [("completion", "request_deadline_exceeded")] * 2 + [("dispatch", "request_deadline_exceeded")])
        self.assertEqual([row["completion_called"] for row in result["execution_trace"]], [True, True, False, False, False])

    def test_deduplicates_queries_and_defers_dependent_work(self):
        calls = []

        def retrieve(query):
            calls.append(query)
            if query == "dependent":
                raise TimeoutError()
            return ["source excerpt"]

        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "same"),
            task("2", "retrieve", "same"),
            task("3", "retrieve", "dependent", ("2",)),
            task("4", "retrieve", "never dispatched", ("3",)),
            task("5", "clarify"),
            task("6", "skip"),
        ]}
        result = replay_dispatch(plan, retrieve)
        self.assertEqual(calls, ["same", "dependent"])
        self.assertEqual(result["rag_dispatch_count"], 2)
        self.assertEqual([row["status"] for row in result["tasks"]],
                         ["completed", "completed", "timeout", "dependency_blocked", "awaiting_input", "handoff"])
        self.assertEqual(result["tasks"][1]["result"], ["source excerpt"])

    def test_unknown_dependencies_never_dispatch(self):
        plan = {"status": "classified_structural_only", "tasks": [task("1", "retrieve", "query", ("missing",))]}
        result = replay_dispatch(plan, lambda _: self.fail("retrieval was dispatched"))
        self.assertEqual(result["rag_dispatch_count"], 0)
        self.assertEqual(result["tasks"], [{"subtask_id": "1", "status": "invalid_dependencies"}])

    def test_trusted_lookup_keeps_equal_text_in_different_scopes_apart(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "same text"), task("2", "retrieve", "same text"), task("3", "retrieve", "same text"),
        ]}
        scope_a = ("same text", "tenant-a", "r2")
        scope_b = ("same text", "tenant-b", "r2")
        result = replay_dispatch(plan, lambda lookup: lookup[1], retrieval_requests={"1": scope_a, "2": scope_b, "3": scope_b})
        self.assertEqual(result["rag_dispatch_count"], 2)
        self.assertEqual([row["result"] for row in result["tasks"]], ["tenant-a", "tenant-b", "tenant-b"])

    def test_missing_or_invalid_trusted_lookup_never_falls_back_to_text(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "untrusted missing"), task("2", "retrieve", "untrusted malformed"),
            task("3", "retrieve", "old query text"), task("4", "retrieve", "dependency", ("1",)),
        ]}
        calls = []

        def retrieve(lookup):
            calls.append(lookup)
            return "trusted result"

        scoped = ("new query", "scope")
        result = replay_dispatch(plan, retrieve, retrieval_requests={"2": [], "3": scoped, "4": ("dependency", "scope")})
        self.assertEqual(calls, [scoped])
        self.assertEqual([row["status"] for row in result["tasks"]],
                         ["abstained", "abstained", "completed", "dependency_blocked"])
        self.assertEqual(result["tasks"][0]["reason"], "missing_trusted_retrieval_request")
        self.assertEqual(result["tasks"][1]["reason"], "invalid_trusted_retrieval_request")

    def test_execution_trace_records_shared_attempt_and_does_not_expose_query(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "private query"), task("2", "retrieve", "private query"),
            task("3", "retrieve", "blocked", ("1",)), task("4", "skip"),
        ]}

        def retrieve(query):
            raise TimeoutError()

        result = replay_dispatch(plan, retrieve, tool_fixtures={"4": lambda: "private payload"},
                                 complete=lambda row, source, parents: {"status": "completed", "result": source},
                                 include_trace=True)
        trace = result["execution_trace"]
        self.assertEqual([row["retrieval_call_id"] for row in trace], [1, 1, None, None])
        self.assertEqual([row["retrieval_status"] for row in trace], ["timeout", "timeout", None, None])
        self.assertEqual([row["tool_status"] for row in trace], [None, None, None, "completed"])
        self.assertEqual([row["completion_called"] for row in trace], [False, False, False, True])
        self.assertNotIn("private", repr(trace))

    def test_retries_share_a_scope_and_respect_the_request_budget_in_task_order(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "same"), task("2", "retrieve", "same"), task("3", "retrieve", "same"),
            task("4", "retrieve", "same", ("1",)),
        ]}
        scope_a, scope_b = ("same", "tenant-a"), ("same", "tenant-b")
        attempts = Counter()
        lock = threading.Lock()

        def retrieve(scope):
            with lock:
                attempts[scope] += 1
                attempt = attempts[scope]
            if attempt == 1:
                raise TimeoutError()
            return scope

        result = replay_dispatch(plan, retrieve, include_trace=True, max_retrieval_retries=1,
                                 retrieval_requests={"1": scope_a, "2": scope_a, "3": scope_b, "4": scope_a})
        self.assertEqual(attempts, {scope_a: 2, scope_b: 1})
        self.assertEqual((result["rag_dispatch_count"], result["rag_attempt_count"]), (2, 3))
        self.assertEqual([row["status"] for row in result["tasks"]], ["completed", "completed", "timeout", "completed"])
        trace = result["execution_trace"]
        self.assertEqual([row["retrieval_call_id"] for row in trace], [1, 1, 2, 1])
        self.assertEqual([row["retrieval_attempt_statuses"] for row in trace],
                         [["timeout", "completed"], ["timeout", "completed"], ["timeout"], ["timeout", "completed"]])

    def test_persistent_retrieval_and_tool_failures_have_bounded_attempts(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "transient"), task("2", "retrieve", "permanent"),
            task("3", "skip"), task("4", "retrieve", "blocked", ("1",)),
        ]}
        calls = Counter()

        def retrieve(query):
            calls[query] += 1
            if query == "transient":
                raise RetryableRetrievalError()
            raise ValueError()

        def read_tool():
            calls["tool"] += 1
            raise TimeoutError()

        result = replay_dispatch(plan, retrieve, include_trace=True, max_retrieval_retries=10, tool_fixtures={"3": read_tool})
        self.assertEqual(calls, {"transient": 2, "permanent": 1, "tool": 1})
        self.assertEqual([row["status"] for row in result["tasks"]], ["failed", "failed", "timeout", "dependency_blocked"])
        self.assertEqual(result["rag_attempt_count"], 3)

    def test_trusted_tool_fixture_unblocks_dependent_retrieval(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "skip"), task("2", "retrieve", "policy", ("1",)), task("3", "clarify"),
        ]}
        result = replay_dispatch(plan, lambda query: query, tool_fixtures={
            "1": lambda: {"status": "from fixture"}, "3": lambda: self.fail("clarify invoked a tool"),
        })
        self.assertEqual(result["tool_dispatch_count"], 1)
        self.assertEqual(result["rag_dispatch_count"], 1)
        self.assertEqual([row["status"] for row in result["tasks"]],
                         ["completed", "completed", "awaiting_input"])

    def test_independent_retrievals_respect_the_concurrency_limit(self):
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        active = maximum = 0

        def retrieve(query):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            try:
                barrier.wait()
                return query
            finally:
                with lock:
                    active -= 1

        plan = {"status": "classified_structural_only", "tasks": [
            task(str(i), "retrieve", f"query-{i}") for i in range(4)
        ]}
        result = replay_dispatch(plan, retrieve, max_concurrency=2)
        self.assertEqual(maximum, 2)
        self.assertEqual(result["rag_dispatch_count"], 4)
        self.assertEqual([row["status"] for row in result["tasks"]], ["completed"] * 4)

    def test_dependency_waits_for_completion_even_when_preparation_succeeds(self):
        calls = []
        def retrieve(query):
            calls.append(query)
            return "source"

        def complete(row, source, parents):
            self.assertEqual(source, "source")
            self.assertFalse(parents)
            return {"status": "failed", "reason": "verification_failed"}

        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "retrieve", "prepared"), task("2", "retrieve", "must wait", ("1",)),
        ]}
        result = replay_dispatch(plan, retrieve, complete=complete)
        self.assertEqual(calls, ["prepared"])
        self.assertEqual([row["status"] for row in result["tasks"]], ["failed", "dependency_blocked"])

    def test_explicit_direct_handoff_can_unlock_a_dependency_using_its_final_result(self):
        seen = []
        def complete(row, source, parents):
            seen.append((row["subtask_id"], source, parents))
            return {"status": "completed", "result": f"verified {row['subtask_id']}"}

        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "skip"), task("2", "retrieve", "follow-up", ("1",)), task("3", "skip"),
        ]}
        result = replay_dispatch(plan, lambda query: f"source for {query}", complete=complete, direct_task_ids=("1",))
        self.assertEqual(seen, [("1", None, {}), ("2", "source for follow-up", {"1": "verified 1"})])
        self.assertEqual([row["status"] for row in result["tasks"]], ["completed", "completed", "handoff"])

    def test_invalid_completion_cannot_unlock_a_dependency(self):
        plan = {"status": "classified_structural_only", "tasks": [
            task("1", "skip"), task("2", "retrieve", "never called", ("1",)),
        ]}
        result = replay_dispatch(plan, lambda _: self.fail("retrieval was dispatched"), direct_task_ids=("1",),
                                 complete=lambda *args: {"status": "completed"})
        self.assertEqual(result["rag_dispatch_count"], 0)
        self.assertEqual(result["tasks"][0]["reason"], "invalid_completion_result")
        self.assertEqual(result["tasks"][1]["status"], "dependency_blocked")
