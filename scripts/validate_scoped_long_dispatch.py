"""Replay request-bound evidence checks, dependencies, and synthetic execution."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

from enterprise_router.long_route import classify_states
from enterprise_router.long_task import plan_request
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.runtime import checkpoint_artifact_hashes, load_agent, load_deployment_policy, load_questions
from validate_classifier_context_window import window
from validate_compositional_routing import request_text
from validate_crossed_evidence_relevance import digest
from validate_integrated_long_route import turn
from validate_joint_dispatch_replay import replay
from validate_rule_lifecycle_proof import cases as rule_cases, decide, lifecycle_heads


VARIANTS = {
    "intact": ("both_current", "skip", "completed"),
    "missing_latest_withdrawal": ("withdrawn_older_body_still_present", "retrieve", "completed"),
    "conflicting_latest_status": ("same_time_disagreement", "retrieve", "completed"),
    "object_unresolved": ("object_not_selected", "clarify", "awaiting_input"),
    "retrieval_timeout": ("withdrawn_older_body_still_present", "retrieve", "timeout"),
    "binding_drift": ("both_current", "abstain", "abstained"),
    "stale_request_scope": ("both_current", "abstain", "abstained"),
    "record_body_changed": ("record_body_changed", "retrieve", "completed"),
    "generation_rejected": ("both_current", "skip", "failed"),
}
METHODS = ("native", "native_384", "scoped", "ignore_snapshot", "ignore_task_binding")
NATIVE_CONFIGS = {"native": 256, "native_384": 384}


@dataclass(frozen=True)
class RuleScope:
    selected: str | None
    version: str
    fields: tuple[str, str]


@dataclass(frozen=True)
class Binding:
    request_digest: str
    text_digest: str
    source_span: tuple[int, int]
    execution_kind: str
    scope: RuleScope | None


def lookup(scope):
    return "核对执行条款 " + " ".join((scope.selected, scope.version, *sorted(scope.fields)))


def scope_for(case):
    return RuleScope(case.selected, case.version, case.fields)


def document_fixtures():
    rules = {(case.family, case.variant): case for case in rule_cases()}
    families = sorted({family for family, _ in rules})
    for size in (2, 4, 8):
        for variant, (source, focus_action, focus_outcome) in VARIANTS.items():
            for repeat in range(3):
                family = families[(repeat + size) % len(families)]
                focus = rules[family, source]
                docs, complete_events = list(focus.documents), list(focus.events)
                texts = [focus.task, "仅在上一项成功完成后，读取交班看板的最新交接时间。"]
                descriptors = [("rule", scope_for(focus)), ("tool", None)]
                expected_actions = [focus_action, "skip"]
                expected_states = [focus_outcome, "completed" if focus_outcome == "completed" else "dependency_blocked"]
                if size >= 4:
                    other_family = families[(families.index(family) + 1) % len(families)]
                    related = rules[other_family, "withdrawn_older_body_still_present"]
                    docs.extend(related.documents)
                    complete_events.extend(related.events)
                    texts.extend((related.task, f"查阅{related.version}中{related.selected}这两项的内网原件。"))
                    descriptors.extend([("rule", scope_for(related))] * 2)
                    expected_actions.extend(["retrieve"] * 2)
                    expected_states.extend(["completed"] * 2)
                if size == 8:
                    texts.extend(("读取前台接收屏此刻的排队数。",
                                  "把给出的标题『首批样张已到齐』译成英文。",
                                  "读取演练台当前的装夹计数。",
                                  "把已给的标题『值守已经结束』译成英文。"))
                    descriptors.extend([("tool", None), ("direct", None), ("tool", None), ("direct", None)])
                    expected_actions.extend(["skip"] * 4)
                    expected_states.extend(["completed"] * 4)
                content = request_text(texts, [])
                history = [turn(f"交接演练使用第{repeat + 1}轮封存记录。")]
                request_digest = digest([*history, turn(content)])
                bindings = {}
                offset = 0
                for index, (text, (execution, scope)) in enumerate(zip(texts, descriptors, strict=True), 1):
                    stop = offset + len(f"{index}. {text}")
                    bindings[f"subtask-{index}"] = Binding(request_digest, digest(text), (offset, stop), execution, scope)
                    offset = stop + 1
                if variant == "binding_drift":
                    key = "subtask-1"
                    bindings[key] = replace(bindings[key], text_digest=digest("较早修订版任务文字"))
                if variant == "stale_request_scope":
                    key = "subtask-1"
                    earlier = [turn("这里沿用昨天值守确认前的旧记录。"), turn(content)]
                    bindings[key] = replace(bindings[key], request_digest=digest(earlier))
                visible_events = list(complete_events)
                if variant == "missing_latest_withdrawal":
                    visible_events = [event for event in visible_events
                                      if not (event.document_key == f"{family}-b" and event.status == "withdrawn")]
                yield {"id": f"{size}:{variant}:{repeat}", "size": size, "variant": variant,
                       "content": content, "history": history, "bindings": bindings, "documents": docs,
                       "visible_events": visible_events, "expected_heads": lifecycle_heads(complete_events),
                       "expected_actions": expected_actions, "expected_states": expected_states,
                       "expected_unique_retrievals": int(focus_action == "retrieve") + int(size >= 4),
                       "timeout_queries": (lookup(scope_for(focus)),) if variant == "retrieval_timeout" else (),
                       "fixture_failures": {"subtask-1": "bad_answer"} if variant == "generation_rejected" else {}}


def valid_binding(task, binding, request_digest):
    return bool(binding and binding.request_digest == request_digest and binding.source_span == tuple(task["source_span"])
                and binding.text_digest == digest(task["text"])
                and ((binding.execution_kind == "rule" and binding.scope is not None)
                     or (binding.execution_kind in ("direct", "tool") and binding.scope is None)))


def native_states(tasks, bindings, documents, history):
    states = []
    for task in tasks:
        binding = bindings.get(task["subtask_id"])
        supplied = binding.scope if binding else None
        clauses = [doc.body for doc in documents
                   if supplied is not None and supplied.selected is not None
                   and supplied.selected in doc.body and supplied.version in doc.body]
        states.append([*history, *(turn(clause) for clause in clauses), turn(task["text"])])
    return states


def route(sample, method, agent, questions, policy):
    plan = plan_request(sample["content"], agent.tok, task_max_tokens=agent.cfg["max_len"])
    if plan["status"] != "ready_structural_only":
        return plan, (), {}, []
    documents, bindings = sample["documents"], sample["bindings"]
    direct, tools, native_raw = [], {}, []
    native_actions = {}
    if method in NATIVE_CONFIGS:
        states = native_states(plan["tasks"], bindings, documents, sample["history"])
        with window(agent, NATIVE_CONFIGS[method]):
            predicted, _ = classify_states(agent, questions, states, policy, 4)
        if not predicted:
            return {**plan, "status": "unsupported", "tasks": [], "reason": "classifier_context_would_truncate"}, (), {}, []
        native_actions = dict(zip((row["subtask_id"] for row in plan["tasks"]), predicted, strict=True))
        native_raw = [row["model_choice"] for row in predicted]
    # Supplied by the synthetic trusted provider, never parsed from user text.
    expected = None if method == "ignore_snapshot" else sample["expected_heads"]
    request_digest = digest([*sample["history"], turn(sample["content"])])
    rows = []
    for task in plan["tasks"]:
        key = task["subtask_id"]
        binding = bindings.get(key)
        bound = valid_binding(task, binding, request_digest) or (binding is not None and method == "ignore_task_binding")
        scope = binding.scope if bound else None
        if not bound:
            action, source = "abstain", "scope_binding_mismatch"
        elif method in NATIVE_CONFIGS:
            action, source = native_actions[key]["action"], "native_checkpoint"
        elif scope is not None:
            action = decide(scope, documents, sample["visible_events"], None, "proof", expected)
            source = "verified_rule_scope"
        else:
            action, source = "skip", "bound_execution_contract"
        if bound and action == "skip":
            if binding.execution_kind == "tool":
                tools[key] = {"kind": "read_only_tool_fixture", "task": key}
            else:
                direct.append(key)
        query = (lookup(scope) if scope and scope.selected is not None else task["text"]) if action == "retrieve" else None
        rows.append({**task, "action": action, "retrieval_query": query, "decision_source": source})
    return {**plan, "status": "classified_structural_only", "tasks": rows}, tuple(direct), tools, native_raw


def output_metrics(totals, sample, plan, dispatch, native_raw):
    actions = [row["action"] for row in plan["tasks"]]
    statuses = [row["status"] for row in dispatch["tasks"]]
    focus_ok = bool(actions) and actions[0] == sample["expected_actions"][0]
    same_outcomes = statuses == sample["expected_states"]
    same_actions = actions == sample["expected_actions"]
    totals.update(
        requests=1, tasks=sample["size"], structurally_covered=len(actions) == sample["size"],
        all_actions_correct=same_actions,
        classifier_projection_rejected=plan.get("reason") == "classifier_context_would_truncate",
        actions_and_dispatch_outcomes_correct=same_actions and same_outcomes,
        native_raw_all_actions_correct=native_raw == sample["expected_actions"],
        correct_actions=sum(a == b for a, b in zip(actions, sample["expected_actions"])),
        incorrect_skip=sum(a == "skip" and b != "skip" for a, b in zip(actions, sample["expected_actions"])),
        focus_correct=focus_ok, exact_dispatch_outcomes=same_outcomes,
        independent_outcomes_correct=bool(statuses) and statuses[2:] == sample["expected_states"][2:],
        dependencies_blocked=statuses.count("dependency_blocked"), verified=dispatch["events"]["verified"],
        retrieval_dispatches=dispatch["retrieval_dispatches"],
        tool_dispatches=dispatch["tool_dispatches"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    rows = list(document_fixtures())
    artifacts = checkpoint_artifact_hashes(args.model)
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    start = perf_counter()
    agent = load_agent(args.model, args.device)
    load_ms = (perf_counter() - start) * 1000
    if agent.cfg["max_len"] != NATIVE_CONFIGS["native"] or max(NATIVE_CONFIGS.values()) > agent.model.encoder.config.max_position_embeddings:
        raise ValueError("Expected a 256-token local checkpoint with support for the wider diagnostic window")
    start = perf_counter()
    classify_states(agent, questions, [[turn("把标题『交接已完成』译成英文。")]], policy, 1)
    first_ms = (perf_counter() - start) * 1000
    report = {"scope": "synthetic end-to-end replay with externally supplied task bindings and rule snapshots",
              "checkpoint_artifacts_sha256": artifacts, "native_device": str(agent.device), "native_precision": "fp32",
              "native_windows": NATIVE_CONFIGS,
              "deterministic_device": "cpu", "cold_load_ms": round(load_ms, 2), "cold_first_route_ms": round(first_ms, 2),
              "requests": len(rows), "tasks": sum(row["size"] for row in rows), "results": {}}
    for method in METHODS:
        sizes, variants, durations, accepted_durations = (defaultdict(Counter), defaultdict(Counter),
                                                           defaultdict(list), defaultdict(list))
        for row in rows:
            start = perf_counter()
            plan, direct, tools, raw = route(row, method, agent, questions, policy)
            elapsed = (perf_counter() - start) * 1000
            durations[row["size"]].append(elapsed)
            if plan["status"] == "classified_structural_only":
                accepted_durations[row["size"]].append(elapsed)
            dispatched = replay(plan, direct=direct, tools=tools, failures=row["fixture_failures"], backend_timeouts=row["timeout_queries"])
            for bucket in (sizes[row["size"]], variants[row["variant"]]):
                output_metrics(bucket, row, plan, dispatched, raw)
            if method == "scoped":
                if [task["action"] for task in plan["tasks"]] != row["expected_actions"]:
                    raise ValueError(f"Unexpected scoped action: {row['id']}")
                if [task["status"] for task in dispatched["tasks"]] != row["expected_states"]:
                    raise ValueError(f"Unexpected scoped dispatch outcome: {row['id']}")
                if dispatched["retrieval_dispatches"] != row["expected_unique_retrievals"]:
                    raise ValueError(f"Incorrect unique retrieval count: {row['id']}")
        report["results"][method] = {
            "by_size": sizes, "by_variant": variants,
            "serial_route_p95_ms_excluding_fixtures": {size: round(nearest_rank_percentile(values, .95), 2)
                                                       for size, values in durations.items()},
            "accepted_route_p95_ms_excluding_fixtures": {size: round(nearest_rank_percentile(values, .95), 2)
                                                         for size, values in accepted_durations.items()},
        }
    report["input_sha256"] = digest([
        {**row, "bindings": {key: asdict(value) for key, value in row["bindings"].items()},
         "documents": [asdict(doc) for doc in row["documents"]],
         "visible_events": [asdict(event) for event in row["visible_events"]],
         "expected_heads": {key: (date, sorted(statuses)) for key, (date, statuses) in row["expected_heads"].items()}}
        for row in rows
    ])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
