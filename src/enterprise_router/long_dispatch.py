"""Dispatch a bounded long-task plan to injected backends for local replay."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from time import monotonic


class RetryableRetrievalError(Exception):
    """A transient retrieval failure declared by the trusted lookup backend."""


def _expired(deadline):
    return deadline is not None and monotonic() >= deadline


def _deadline_outcome():
    return {"status": "timeout", "reason": "request_deadline_exceeded"}


def _invoke(deadline, callback, *args):
    if _expired(deadline):
        return _deadline_outcome(), False
    try:
        value = callback(*args) if deadline is None else callback(*args, deadline=deadline)
        outcome = {"status": "completed", "result": value}
    except TimeoutError:
        outcome = {"status": "timeout"}
    except RetryableRetrievalError:
        outcome = {"status": "failed", "reason": "retryable_retrieval"}
    except Exception:
        outcome = {"status": "failed"}
    return (_deadline_outcome() if _expired(deadline) else outcome), True


def _finish(complete, task, prepared, parents, deadline):
    invocation, called = _invoke(deadline, complete, task, prepared["result"], parents)
    if invocation["status"] != "completed":
        return {**invocation, "stage": "completion"}, called
    result = invocation["result"]
    if (not isinstance(result, dict) or result.get("status") not in ("completed", "abstained", "timeout", "failed")
            or (result["status"] == "completed" and "result" not in result)):
        return {"status": "failed", "stage": "completion", "reason": "invalid_completion_result"}, called
    return {**result, "stage": "completion"}, called


def _finish_retrievals(scheduled, queries, pool, retrieve, remaining, deadline):
    retries = []
    for query in dict.fromkeys(scheduled.values()):
        record = queries[query]
        if record["result"] is not None:
            continue
        first, called = record["future"].result()
        if called:
            record["attempts"].append(first["status"])
        transient = first["status"] == "timeout" or first.get("reason") == "retryable_retrieval"
        if called and transient and remaining and not _expired(deadline):
            remaining -= 1
            record["future"] = pool.submit(_invoke, deadline, retrieve, query)
            retries.append(record)
        else:
            record["result"] = first
    for record in retries:
        result, called = record["future"].result()
        record["result"] = result
        if called:
            record["attempts"].append(result["status"])
    return remaining


def replay_dispatch(plan, retrieve, *, tool_fixtures=None, max_concurrency=2, complete=None, direct_task_ids=(),
                    retrieval_requests=None, include_trace=False, max_retrieval_retries=0, deadline=None):
    """Execute eligible retrievals once per request and merge in source order.

    The caller supplies a bounded retrieval callback and may associate trusted
    tool fixtures with skip tasks. Unhandled actions are handed back to the caller.
    With a completion callback, dependencies wait for a completed final result.
    The callback receives the task, prepared source (if any), and final parent
    results keyed by subtask ID. Only explicitly listed direct tasks may bypass
    source preparation. The callback returns a terminal status and, on success,
    a result for dependent tasks.

    A trusted caller may supply hashable retrieval requests keyed by subtask
    ID. These are the deduplication keys and the arguments passed to retrieve.
    A missing or invalid binding in this mode abstains before any lookup.

    With a positive retry budget, each unique lookup can retry once after a
    timeout or an explicit RetryableRetrievalError. The request-wide budget is
    allocated in task order within each ready batch. Both attempts use the same
    lookup. The optional trace records attempt statuses without query text.

    An optional deadline is an absolute time.monotonic() value. In this mode
    callbacks receive the same deadline as a keyword argument. Dispatch checks
    it before and after each callback; callbacks must bound their own waits.
    Dispatch waits for already running callbacks, even if they ignore the deadline.
    """
    if not 1 <= max_concurrency <= 8:
        raise ValueError("max_concurrency must be between 1 and 8")
    if type(max_retrieval_retries) is not int or max_retrieval_retries < 0:
        raise ValueError("max_retrieval_retries must be a nonnegative integer")
    if deadline is not None and (type(deadline) not in (int, float)
                                 or (type(deadline) is float and not isfinite(deadline))):
        raise ValueError("deadline must be a finite monotonic timestamp")
    tasks = plan["tasks"]
    if plan["status"] != "classified_structural_only":
        result = {"status": "unavailable", "tasks": [], "rag_dispatch_count": 0, "tool_dispatch_count": 0}
        if include_trace:
            result["execution_trace"] = []
            result["rag_attempt_count"] = 0
        return result
    ids = [task["subtask_id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate subtask id")
    results = {}
    trace = ({key: {"subtask_id": key, "retrieval_call_id": None, "retrieval_status": None, "retrieval_attempt_statuses": [],
                    "tool_status": None, "completion_called": False} for key in ids} if include_trace else None)
    queries = {}
    retries_remaining = max_retrieval_retries
    pending = list(tasks)
    tools = tool_fixtures or {}
    direct = set(direct_task_ids)
    tool_calls = retrieval_calls = 0
    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        while pending:
            ready = [task for task in pending if all(key in results for key in task["dependencies"])]
            if not ready:
                results.update((task["subtask_id"], {"status": "invalid_dependencies"}) for task in pending)
                break
            scheduled, prepared = {}, {}
            for task in ready:
                key = task["subtask_id"]
                action = task["action"]
                if any(results[parent]["status"] != "completed" for parent in task["dependencies"]):
                    prepared[key] = {"status": "dependency_blocked"}
                elif _expired(deadline):
                    prepared[key] = {**_deadline_outcome(), "stage": "dispatch"}
                elif action == "retrieve" and task["retrieval_query"]:
                    query = task["retrieval_query"] if retrieval_requests is None else retrieval_requests.get(key)
                    if retrieval_requests is not None:
                        if query is None:
                            prepared[key] = {"status": "abstained", "reason": "missing_trusted_retrieval_request"}
                            continue
                        try:
                            hash(query)
                        except TypeError:
                            prepared[key] = {"status": "abstained", "reason": "invalid_trusted_retrieval_request"}
                            continue
                    if query not in queries:
                        queries[query] = {"id": None, "future": pool.submit(_invoke, deadline, retrieve, query),
                                          "result": None, "attempts": []}
                    scheduled[key] = query
                elif action == "skip" and key in tools:
                    prepared[key], called = _invoke(deadline, tools[key])
                    tool_calls += called
                    if trace is not None and called:
                        trace[key]["tool_status"] = prepared[key]["status"]
                elif action == "skip" and complete is not None and key in direct:
                    prepared[key] = {"status": "completed", "result": None}
                else:
                    prepared[key] = {"status": {"skip": "handoff", "clarify": "awaiting_input",
                                                "abstain": "abstained"}.get(action, "unsupported")}
            retries_remaining = _finish_retrievals(scheduled, queries, pool, retrieve, retries_remaining, deadline)
            for key, query in scheduled.items():
                record = queries[query]
                prepared[key] = record["result"]
                if record["attempts"]:
                    if record["id"] is None:
                        retrieval_calls += 1
                        record["id"] = retrieval_calls
                    if trace is not None:
                        trace[key]["retrieval_call_id"] = record["id"]
                        trace[key]["retrieval_status"] = record["attempts"][-1]
                        trace[key]["retrieval_attempt_statuses"] = record["attempts"].copy()
            for task in ready:
                key = task["subtask_id"]
                outcome = prepared[key]
                if complete is not None and outcome["status"] == "completed":
                    parents = {parent: results[parent]["result"] for parent in task["dependencies"]}
                    outcome, called = _finish(complete, task, outcome, parents, deadline)
                    if trace is not None:
                        trace[key]["completion_called"] = called
                elif complete is not None and outcome["status"] in ("timeout", "failed") and "stage" not in outcome:
                    outcome = {**outcome, "stage": "retrieval" if task["action"] == "retrieve" else "tool"}
                results[key] = outcome
            pending = [task for task in pending if task["subtask_id"] not in results]
    result = {"status": "replayed", "rag_dispatch_count": retrieval_calls, "tool_dispatch_count": tool_calls,
              "tasks": [{**results[key], "subtask_id": key} for key in ids]}
    if trace is not None:
        result["execution_trace"] = list(trace.values())
        result["rag_attempt_count"] = sum(len(record["attempts"]) for record in queries.values())
    return result
