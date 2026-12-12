"""Long-request classification with explicit limits on retained context."""
from __future__ import annotations

import time

from .long_task import plan_request
from .runtime import LABELS, apply_policy, encode_rows, probabilities, raw_logits


def classify_states(agent, questions, states, policy, batch_size, *, require_coverage=True):
    """Score states using the checkpoint's input budget and policy rounding."""
    from laya.common import temp_bucket

    if batch_size not in (1, 2, 4, 8):
        raise ValueError("batch_size must be 1, 2, 4 or 8")
    began = time.perf_counter()
    items = encode_rows(agent, questions, [{"label": "skip", "state": state} for state in states],
                        agent.cfg["max_len"], agent.cfg["head_max_len"])
    encoded = time.perf_counter()
    lengths = [len(item["ids"]) for item in items]
    truncated = sum(item["state_truncated"] for item in items)
    timing = {"encode_ms": (encoded - began) * 1000, "encoded_rows": len(items),
              "encoded_tokens": sum(lengths), "truncated_rows": truncated,
              "padded_tokens": 0, "forward_ms": 0.0, "forward_batches": 0}
    if truncated and require_coverage:
        return [], timing

    logits, forward = raw_logits(agent, items, batch_size)
    temperature = agent.temperature_by_options.get(temp_bucket(0, len(LABELS)), agent.temperature[0])
    scores = probabilities(logits, temperature).tolist()
    decisions = []
    for row, choice_index in zip(scores, logits.argmax(-1).tolist(), strict=True):
        choice = LABELS[choice_index]
        rounded = [round(score, 4) for score in row]
        action = choice if policy is None else apply_policy(rounded, policy, choice)
        decisions.append({"action": action, "model_choice": choice,
                          "probabilities": dict(zip(LABELS, rounded)),
                          "fallback_used": policy is not None and policy.get("version") != 3
                          and action != choice})
    timing.update({
        "forward_ms": sum(forward) * 1000,
        "forward_batches": len(forward),
        "padded_tokens": sum(max(lengths[start:start + batch_size])
                             * len(lengths[start:start + batch_size])
                             for start in range(0, len(lengths), batch_size)),
    })
    return decisions, timing


def classify_request(agent, questions, state, policy, batch_size=4):
    """Project task-local contexts and retain a trace for every classified task."""
    from laya.common import serialize_state

    began = time.perf_counter()
    if not state or state[-1]["role"] != "user":
        return {"path": "long", "status": "unsupported", "action": "unsupported",
                "reason": "missing_current_user_turn", "tasks": []}
    plan = plan_request(state[-1]["content"], agent.tok, task_max_tokens=agent.cfg["max_len"])
    if len(state) > 1 and len(agent.tok(serialize_state(state), add_special_tokens=False)["input_ids"]) > 4096:
        return {**plan, "status": "unsupported", "action": "unsupported",
                "reason": "conversation_token_budget_exceeded", "tasks": []}
    if plan["path"] == "short" or plan["status"] == "unsupported":
        return plan
    planned = time.perf_counter()
    projected = [
        [*state[:-1], {"role": "user",
                       "content": "\n".join(part for part in (task["shared_context"], task["text"]) if part)}]
        for task in plan["tasks"]
    ]
    decisions, timing = classify_states(agent, questions, projected, policy, batch_size)
    plan["timing"] = {**timing, "split_ms": (planned - began) * 1000,
                      "total_ms": (time.perf_counter() - began) * 1000}
    if not decisions:
        return {**plan, "status": "unsupported", "action": "unsupported",
                "reason": "classifier_context_would_truncate", "tasks": []}
    tasks = [
        {**task, **decision, "coverage_status": "structural_context_retained",
         "decision_source": "batch_logits" if policy is None else "checkpoint_policy",
         "retrieval_query": task_state[-1]["content"] if decision["action"] == "retrieve" else None}
        for task, decision, task_state in zip(plan["tasks"], decisions, projected, strict=True)
    ]
    actions = {task["action"] for task in tasks}
    # The summary must preserve unresolved work even if another task can be retrieved.
    action = next(label for label in ("abstain", "retrieve", "clarify", "skip") if label in actions)
    return {**plan, "status": "classified_structural_only", "action": action, "tasks": tasks}
