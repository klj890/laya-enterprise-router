"""Keep routed actions, observed dispatch, and checked completion separate."""

from collections import defaultdict

from .protocol import cluster_bootstrap_interval, final_action_metrics


EXECUTION_ACTIONS = {"retrieve": "retrieve", "direct": "skip", "live_tool": "skip", "clarify": "clarify"}
PREPARATION_STATUSES = {None, "completed", "timeout", "failed"}


def _index(rows, name):
    indexed = {row["subtask_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate subtask in {name}")
    return indexed


def _dispatch_index(plan, dispatch):
    if any(type(dispatch[field]) is not int or dispatch[field] < 0
           for field in ("rag_dispatch_count", "tool_dispatch_count")):
        raise ValueError("Invalid dispatch counts")
    terminal = _index(dispatch["tasks"], "dispatch outcomes")
    trace = _index(dispatch["execution_trace"], "execution trace")
    if terminal.keys() != trace.keys() or not terminal.keys() <= plan.keys():
        raise ValueError("Dispatch and trace do not identify the same planned tasks")
    if dispatch["status"] == "replayed":
        if terminal.keys() != plan.keys():
            raise ValueError("Replay is missing a planned task outcome")
    elif dispatch["status"] != "unavailable" or terminal:
        raise ValueError("Invalid replay status")

    call_statuses = {}
    tools = 0
    for row in trace.values():
        call, retrieval = row["retrieval_call_id"], row["retrieval_status"]
        tool, completion = row["tool_status"], row["completion_called"]
        attempts = row.get("retrieval_attempt_statuses", [] if call is None else [retrieval])
        if (retrieval not in PREPARATION_STATUSES or tool not in PREPARATION_STATUSES
                or not isinstance(attempts, list) or len(attempts) > 2
                or any(status not in ("completed", "timeout", "failed") for status in attempts)
                or bool(attempts) != (call is not None)
                or (attempts and (attempts[-1] != retrieval or "completed" in attempts[:-1]))
                or (call is None) != (retrieval is None) or type(completion) is not bool
                or (completion and (retrieval in ("timeout", "failed") or tool in ("timeout", "failed")))):
            raise ValueError("Malformed execution stage trace")
        if call is not None:
            if type(call) is not int or call < 1 or call_statuses.setdefault(call, attempts) != attempts:
                raise ValueError("Inconsistent shared retrieval trace")
        tools += tool is not None
    if set(call_statuses) != set(range(1, dispatch["rag_dispatch_count"] + 1)) or tools != dispatch["tool_dispatch_count"]:
        raise ValueError("Dispatch counts do not match the observed stage trace")
    attempts = sum(map(len, call_statuses.values()))
    declared_attempts = dispatch.get("rag_attempt_count", dispatch["rag_dispatch_count"])
    if type(declared_attempts) is not int or declared_attempts != attempts:
        raise ValueError("Retrieval attempt count does not match the observed trace")
    return terminal, trace, attempts


def measure_replay(reference, plan, dispatch, verification):
    """Bind a synthetic or captured replay to reference tasks and output checks."""
    expected = _index(reference, "reference")
    proposed = _index(plan["tasks"], "route plan")
    terminal, trace, attempts = _dispatch_index(proposed, dispatch)
    for key, passed in verification.items():
        if (type(passed) is not bool or key not in terminal or terminal[key]["status"] != "completed"
                or not trace[key]["completion_called"]):
            raise ValueError("Result check must identify a task whose completion callback returned")
    observations = []
    reference_bound_calls = set()
    unbound_links = 0
    for key, reference_task in expected.items():
        execution = reference_task["expected_execution"]
        label = reference_task["gold_action"]
        if EXECUTION_ACTIONS.get(execution) != label:
            raise ValueError(f"Invalid reference execution mode for {key}")
        route = proposed.get(key, {})
        observed = trace.get(key, {})
        matched = bool(route) and all(route.get(field) == reference_task[field]
                                      for field in ("text", "source_span", "dependencies") if field in reference_task)
        action = route.get("action", "missing") if matched else "missing"
        status = terminal.get(key, {}).get("status", "missing")
        checked = verification.get(key)
        call = observed.get("retrieval_call_id")
        if matched and call is not None:
            reference_bound_calls.add(call)
        elif call is not None:
            unbound_links += 1
        retrieved = matched and call is not None
        retrieval_ok = retrieved and observed.get("retrieval_status") == "completed"
        tool_called = observed.get("tool_status") is not None
        tool_ok = observed.get("tool_status") == "completed"
        if execution == "clarify":
            correct = action == label and status == "awaiting_input" and not retrieved and not tool_called
        else:
            sources_ok = {
                "retrieve": retrieval_ok,
                "live_tool": tool_ok and not retrieved,
                "direct": not retrieved and not tool_called,
            }[execution]
            correct = action == label and status == "completed" and checked is True and sources_ok
        observations.append({
            "gold_action": label, "final_action": action, "fallback_used": bool(route.get("fallback_used")),
            "retrieval_attempted": retrieved, "retrieval_succeeded": retrieval_ok, "tool_attempted": tool_called,
            "status": status, "verified": checked, "correct_outcome": correct, "structure_matched": matched,
            "unfinished": (not matched or status not in ("completed", "awaiting_input")
                           or (status == "completed" and checked is None)),
        })
    extra = proposed.keys() - expected.keys()
    unbound_links += sum(trace.get(key, {}).get("retrieval_call_id") is not None for key in extra)
    return {
        "tasks": observations, "extra_planned_tasks": len(extra), "extra_executed_tasks": sum(
            key in trace and (trace[key]["retrieval_call_id"] is not None or trace[key]["tool_status"] is not None
                              or trace[key]["completion_called"]) for key in extra),
        "retrieval_calls": dispatch["rag_dispatch_count"], "retrieval_attempts": attempts, "tool_calls": dispatch["tool_dispatch_count"],
        "unbound_retrieval_calls": dispatch["rag_dispatch_count"] - len(reference_bound_calls),
        "unbound_retrieval_links": unbound_links,
        "exact_outcome": bool(observations) and not extra and all(row["correct_outcome"] for row in observations),
    }


def _ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "estimate": numerator / denominator if denominator else None}


def summarize_replays(requests):
    tasks = [row for request in requests for row in request["tasks"]]
    required = [row for row in tasks if row["gold_action"] == "retrieve"]
    nonrag = [row for row in tasks if row["gold_action"] != "retrieve"]
    skipped = [row for row in nonrag if row["gold_action"] == "skip"]
    clarify = [row for row in nonrag if row["gold_action"] == "clarify"]
    nonrag_requests = [request for request in requests if request["tasks"]
                       and all(row["gold_action"] != "retrieve" for row in request["tasks"])]
    by_size = defaultdict(list)
    for request in requests:
        by_size[str(len(request["tasks"]))].append(request)

    def outcomes(rows, field):
        return _ratio(sum(bool(row[field]) for row in rows), len(rows))

    return {
        "recommendations": final_action_metrics([{**row, "unfinished": False} for row in tasks]),
        "executions": {
            "required_retrieval_attempted": outcomes(required, "retrieval_attempted"),
            "required_retrieval_prepared": outcomes(required, "retrieval_succeeded"),
            "required_retrieval_verified_correct": outcomes(required, "correct_outcome"),
            "nonrag_retrieval_attempted": outcomes(nonrag, "retrieval_attempted"),
            "skip_retrieval_attempted": outcomes(skipped, "retrieval_attempted"),
            "clarify_retrieval_attempted": outcomes(clarify, "retrieval_attempted"),
            "nonrag_request_retrieval_attempted": _ratio(sum(request["retrieval_calls"] > 0 for request in nonrag_requests),
                                                       len(nonrag_requests)),
            "requests_with_unbound_retrieval_links": _ratio(sum(request["unbound_retrieval_links"] > 0 for request in requests),
                                                          len(requests)),
            "skip_observed_wrong_clarify": _ratio(sum(row["status"] == "awaiting_input" for row in skipped), len(skipped)),
            "skip_correct": outcomes(skipped, "correct_outcome"),
            "clarify_correct": outcomes(clarify, "correct_outcome"),
            "fallback_requests": _ratio(sum(any(row["fallback_used"] for row in request["tasks"]) for request in requests),
                                        len(requests)),
            "unfinished_subtasks": outcomes(tasks, "unfinished"),
            "unfinished_requests": _ratio(sum(bool(request["extra_planned_tasks"])
                                              or any(row["unfinished"] for row in request["tasks"]) for request in requests),
                                          len(requests)),
            "checked_completed_outputs": sum(row["verified"] is not None for row in tasks),
            "incorrect_checked_outputs": sum(row["verified"] is False for row in tasks),
            "unknown_completed_outputs": sum(row["status"] == "completed" and row["verified"] is None for row in tasks),
            "unique_retrieval_calls": sum(request["retrieval_calls"] for request in requests),
            "retrieval_attempts": sum(request["retrieval_attempts"] for request in requests),
            "retrieval_retries": sum(request["retrieval_attempts"] - request["retrieval_calls"] for request in requests),
            "unbound_retrieval_calls": sum(request["unbound_retrieval_calls"] for request in requests),
            "unbound_retrieval_links": sum(request["unbound_retrieval_links"] for request in requests),
            "requests_with_retrieval_retry": _ratio(sum(request["retrieval_attempts"] > request["retrieval_calls"]
                                                       for request in requests), len(requests)),
            "subtasks_using_retrieval_calls": (sum(row["retrieval_attempted"] for row in tasks)
                                                + sum(request["unbound_retrieval_links"] for request in requests)),
            "unique_tool_calls": sum(request["tool_calls"] for request in requests),
            "extra_executed_tasks": sum(request["extra_executed_tasks"] for request in requests),
            "unmatched_reference_tasks": sum(not row["structure_matched"] for row in tasks),
        },
        "exact_request_outcomes": outcomes(requests, "exact_outcome"),
        "exact_request_outcomes_by_size": {size: outcomes(rows, "exact_outcome") for size, rows in sorted(by_size.items())},
    }


def long_replay_intervals(requests):
    """Compute long-request intervals using families, or request IDs as singleton families."""
    fields = ("required_retrieval_verified_correct", "nonrag_retrieval_attempted", "skip_retrieval_attempted",
              "clarify_retrieval_attempted", "nonrag_request_retrieval_attempted", "skip_correct",
              "skip_observed_wrong_clarify", "clarify_correct",
              "fallback_requests", "unfinished_requests", "unfinished_subtasks", "requests_with_unbound_retrieval_links")
    names = (*fields, "exact_request_outcomes", *(f"exact_request_outcomes_{size}" for size in (2, 4, 8)))
    contributions = {name: [] for name in names}
    for request in requests:
        family = request.get("scenario_family_id")
        if not isinstance(family, str) or not family:
            raise ValueError("Each replay requires a scenario_family_id")
        summary = summarize_replays([request])
        metrics = {field: summary["executions"][field] for field in fields}
        metrics["exact_request_outcomes"] = summary["exact_request_outcomes"]
        metrics.update({f"exact_request_outcomes_{size}": ratio for size, ratio in
                        summary["exact_request_outcomes_by_size"].items() if size in ("2", "4", "8")})
        for name, metric in metrics.items():
            if metric["denominator"]:
                contributions[name].append({"scenario_family_id": family, **metric})
    intervals = {}
    for name, rows in contributions.items():
        result = cluster_bootstrap_interval(rows)
        if result["status"] == "ok" and result["lower"] == result["upper"]:
            result.update(status="degenerate_resampling", lower=None, upper=None)
        intervals[name] = result
    return intervals
