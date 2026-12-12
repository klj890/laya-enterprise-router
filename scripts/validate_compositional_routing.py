"""Replay scope/version joins and reference-scoped native routing on synthetic requests."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from transformers import AutoTokenizer

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.long_route import classify_states
from enterprise_router.long_task import plan_request
from enterprise_router.runtime import LABELS, load_agent, load_questions
from validate_crossed_evidence_relevance import MULTI_PASSAGE, digest
from validate_lexical_routing import score_predictions


FAMILIES = (
    ("technical", "测温盒"), ("technical", "卷线器"), ("technical", "门封条"),
    ("operations", "北区站"), ("operations", "东段线"), ("operations", "望江点"),
    ("business", "续订包"), ("business", "回购单"), ("business", "修订单"),
    ("general", "东展厅"), ("general", "一号库"), ("general", "北阅室"),
)
FIELDS = ("时限", "复核", "交接", "区位", "时段", "表单", "轮次", "签发")
VALUES = ("三天", "双人", "北柜", "一楼", "上午", "丁表", "两轮", "值班岗")
VARIANTS = ("present", "index_only", "wrong_revision", "wrong_scope", "conflicting_rules",
            "ambiguous_current", "different_current", "mixed")
TASK = re.compile(r"查〔([^〔〕]+)〕的〔([^〔〕]+)〕。")
RECORD_FIELDS = {"当前": 3, "规则": 5, "索引": 5}


def request_text(task_texts, materials):
    return "\n".join([*materials, *(f"{i}. {task}" for i, task in enumerate(task_texts, 1))])


def structured_cases():
    for index, (domain, scope) in enumerate(FAMILIES):
        size = (2, 4, 8)[index % 3]
        fields = FIELDS[:size]
        secondary = f"附{scope}"
        anchor = f"共{scope}"
        scopes = [scope, secondary, *([scope] if size > 2 else []), *([anchor] * max(0, size - 3))]
        texts = [f"查〔{target}〕的〔{field}〕。" for target, field in zip(scopes, fields, strict=True)]
        for variant in VARIANTS:
            primary = "甲" if variant == "different_current" else "乙"
            rows = [("当前", scope, primary)]
            if variant != "mixed":
                rows.append(("当前", scopes[1], "乙"))
            if size > 3:
                rows.append(("当前", anchor, "乙"))
            if variant == "ambiguous_current":
                rows.append(("当前", scope, "甲"))

            base_rules = [("规则", target, "乙", field, VALUES[pos])
                          for pos, (target, field) in enumerate(zip(scopes, fields, strict=True))]
            rows += base_rules[1:]
            if variant in {"index_only", "mixed"}:
                rows.append(("索引", scope, primary, fields[0], "条款存档"))
            elif variant in {"present", "ambiguous_current", "different_current", "conflicting_rules"}:
                rows.append(base_rules[0])
            if variant in {"present", "different_current"}:
                rows.append(base_rules[0])
                rows.extend((kind, target, "甲", field, value) for kind, target, _, field, value in base_rules[1:]
                            if target == scope)
            if variant == "conflicting_rules":
                rows.append(("规则", scope, primary, fields[0], "五天"))
            rows.extend([("规则", scope, "甲", fields[0], "七天"), ("规则", f"旧{scope}", "乙", fields[0], "九天")])

            expected = ["skip"] * size
            if variant in {"index_only", "wrong_revision", "wrong_scope", "conflicting_rules", "mixed"}:
                expected[0] = "retrieve"
            if variant == "ambiguous_current":
                expected = ["clarify" if target == scope else "skip" for target in scopes]
            if variant == "mixed":
                expected[1] = "clarify"
            # Isolate wrong-revision and wrong-scope controls by removing the other decoy.
            if variant == "wrong_revision":
                rows.pop()
            if variant == "wrong_scope":
                rows.pop(-2)
            layout = "present" if variant == "different_current" else variant
            random.Random(digest((scope, layout))).shuffle(rows)
            yield {"family": scope, "domain": domain, "variant": variant, "texts": texts, "expected": expected,
                   "content": request_text(texts, ["｜".join(row) for row in rows])}


def read_records(context):
    records = []
    offset = 0
    for line in context.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        parts = text.split("｜")
        if len(parts) != RECORD_FIELDS.get(parts[0]) or any(not value.strip() or value != value.strip() for value in parts):
            raise ValueError("Unsupported evidence syntax")
        records.append((parts, (offset, offset + len(text))))
        offset += len(line)
    if not records:
        raise ValueError("An explicit evidence block is required")
    return records


def joined_task(task, records, *, ignore=None):
    match = TASK.fullmatch(task["text"])
    if not match:
        raise ValueError("Unsupported scoped task syntax")
    target, field = match.groups()
    current = defaultdict(list)
    for columns, span in records:
        if columns[0] == "当前" and columns[1] == target:
            current[columns[2]].append(span)
    if len(current) != 1:
        return {**task, "action": "clarify", "retrieval_query": None, "reason": "unresolved_selection",
                "selection_spans": [span for spans in current.values() for span in spans], "rule_spans": []}

    revision, selection_spans = next(iter(current.items()))
    values = defaultdict(list)
    clues = []
    for columns, span in records:
        if columns[0] == "当前":
            continue
        kind, scope, version, attribute, value = columns
        if (attribute == field and (scope == target or ignore == "scope")
                and (version == revision or ignore == "version")):
            if kind == "规则":
                values[value].append(span)
            else:
                clues.append(span)
    has_rule = len(values) == 1 or bool(values) and ignore == "conflict"
    reason = "resolved_rule" if has_rule else "conflicting_rules" if values else "rule_missing"
    return {**task, "action": "skip" if has_rule else "retrieve", "reason": reason,
            "retrieval_query": None if has_rule else f"{target} {revision} {field}",
            "selection_spans": selection_spans, "rule_spans": [span for spans in values.values() for span in spans],
            "clue_spans": clues}


def action_rows(key, reference):
    return [{"id": f"{key}:{i}", "request_id": key, "label": action,
             "expected_execution": "direct" if action == "skip" else action}
            for i, action in enumerate(reference, 1)]


def structural(tokenizer, content, texts):
    plan = plan_request(content, tokenizer)
    if plan["status"] != "ready_structural_only" or [task["text"] for task in plan["tasks"]] != list(texts):
        raise ValueError(f"Structural projection failed: {plan.get('reason')}")
    return plan


def summarize(rows, predictions):
    summary = score_predictions(rows, predictions, group_by_request=True)
    del summary["predictions"]
    all_correct = defaultdict(lambda: True)
    for row, prediction in zip(rows, predictions, strict=True):
        all_correct[row["request_id"]] &= prediction == row["label"]
    return {**summary, "correct_requests": sum(all_correct.values()), "requests": len(all_correct)}


def summarize_natural(rows, predictions):
    by_variant = defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        by_variant[row["request_id"].split(":", 1)[1]].append((row, prediction))
    return {**summarize(rows, predictions), "by_variant": {
        name: {"action_correct": sum(row["label"] == prediction for row, prediction in cases), "actions": len(cases)}
        for name, cases in by_variant.items()}}


def run_structured(tokenizer):
    cases = list(structured_cases())
    arms = {"joined": None, "ignore_version": "version", "ignore_scope": "scope", "ignore_conflicts": "conflict"}
    predictions = {name: [] for name in arms}
    per_variant = {name: Counter() for name in arms}
    references = []
    dispatches = Counter()
    reasons = Counter()
    verified_switches = 0
    for case in cases:
        variant, texts, expected = case["variant"], case["texts"], case["expected"]
        plan = structural(tokenizer, case["content"], texts)
        key = f"{case['family']}:{variant}"
        references.extend(action_rows(key, expected))
        source = plan["tasks"][0]["shared_context"]
        records = read_records(source)
        if any(task["shared_context"] != source for task in plan["tasks"]):
            raise ValueError("Tasks lost the same shared material")
        if not case["content"].startswith(source + "\n"):
            raise ValueError("Shared context offsets differ from request offsets")
        for name, ignore in arms.items():
            tasks = [joined_task(task, records, ignore=ignore) for task in plan["tasks"]]
            actions = [task["action"] for task in tasks]
            predictions[name].extend(actions)
            per_variant[name][variant] += actions == expected
            if name != "joined":
                continue
            known_spans = {span for _, span in records}
            for task in tasks:
                reasons[task["reason"]] += 1
                used = [*task["selection_spans"], *task["rule_spans"], *task.get("clue_spans", ())]
                if not set(used) <= known_spans or any(source[start:stop] != case["content"][start:stop] for start, stop in used):
                    raise ValueError("Evidence trace did not resolve to the source text")
            if variant in {"present", "different_current"}:
                expected_value = "七天" if variant == "different_current" else "三天"
                if {source[start:stop].split("｜")[-1] for start, stop in tasks[0]["rule_spans"]} != {expected_value}:
                    raise ValueError("The selected first-task rule does not match the active version")
                if variant == "different_current":
                    before = next(other["content"] for other in cases if other["family"] == case["family"]
                                  and other["variant"] == "present")
                    target = case["family"]
                    if before.replace(f"当前｜{target}｜乙\n", f"当前｜{target}｜甲\n", 1) != case["content"]:
                        raise ValueError("The active-version pair changed other request text")
                    verified_switches += 1
            replay = replay_dispatch({**plan, "status": "classified_structural_only", "tasks": tasks}, lambda query: query)
            if ([row["subtask_id"] for row in replay["tasks"]] != [task["subtask_id"] for task in tasks]
                    or [row["status"] for row in replay["tasks"]] != [
                        {"skip": "handoff", "retrieve": "completed", "clarify": "awaiting_input"}[action] for action in actions]):
                raise ValueError("Local dispatcher lost or executed a different subtask")
            dispatches["mock_retrieval_calls"] += replay["rag_dispatch_count"]
            dispatches["mock_tool_calls"] += replay["tool_dispatch_count"]
    return {"sha256": digest(cases), "families": len(FAMILIES), "requests": len(cases), "subtasks": len(references),
            "requests_per_variant": dict(Counter(case["variant"] for case in cases)), "joined_reasons": reasons,
            "verified_version_switch_pairs": verified_switches,
            "dispatch": dispatches, "arms": {name: {**summarize(references, actions), "complete_by_variant": per_variant[name]}
                                               for name, actions in predictions.items()}}


def natural_rows(tokenizer):
    variants = {"all": ((0, 1, 2, 3), ("skip", "skip")), "no_current": ((1, 2, 3), ("clarify", "clarify")),
                "no_first_rule": ((0, 2, 3), ("retrieve", "skip")), "no_second_rule": ((0, 1, 3), ("skip", "retrieve"))}
    unfiltered, reference = [], []
    for family, _, first, second, *materials in MULTI_PASSAGE:
        for name, (kept, actions) in variants.items():
            key = f"{family}:{name}"
            content = request_text((first, second), [materials[i] for i in kept])
            plan = structural(tokenizer, content, (first, second))
            for rule, (task, row) in enumerate(zip(plan["tasks"], action_rows(key, actions), strict=True), 1):
                relevant = [materials[i] for i in kept if i in (0, rule)]
                unfiltered.append({**row, "state": [{"role": "user", "content": "\n".join((task["shared_context"], task["text"]))}]})
                reference.append({**row, "state": [{"role": "user", "content": "\n".join([*relevant, task["text"]])}]})
    return unfiltered, reference


def score_native(rows, agent, questions):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["request_id"]].append(row)
    actions = []
    blocked = set()
    truncated = 0
    for request, members in grouped.items():
        decisions, timing = classify_states(agent, questions, [row["state"] for row in members], None, 8)
        truncated += timing["truncated_rows"]
        if timing["truncated_rows"] and not decisions:
            blocked.add(request)
            actions.extend(["unsupported"] * len(members))
        elif len(decisions) == len(members):
            actions.extend(row["action"] for row in decisions)
        else:
            raise ValueError("Unexpected number of native decisions")
    return actions, blocked, {"truncated_rows": truncated, "unsupported_requests": len(blocked),
                              **summarize_natural(rows, actions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    structured = run_structured(tokenizer)
    unfiltered, reference = natural_rows(tokenizer)
    model_path = Path("checkpoints/run-3")
    agent, questions = load_agent(model_path, args.device), load_questions(model_path / "schema.json")
    with (model_path / "model.safetensors").open("rb") as weight:
        checkpoint = hashlib.file_digest(weight, "sha256").hexdigest()
    raw_predictions, raw_blocked, raw_summary = score_native(unfiltered, agent, questions)
    scoped_predictions, scoped_blocked, scoped_summary = score_native(reference, agent, questions)
    paired = [(row, raw, scoped) for row, raw, scoped in zip(unfiltered, raw_predictions, scoped_predictions, strict=True)
              if row["request_id"] not in raw_blocked | scoped_blocked]
    report = {"scope": "synthetic development; explicit record join and native natural-text ablation; no live backends",
              "structured_cpu": structured,
              "natural": {"families": len(MULTI_PASSAGE), "requests": len({row['request_id'] for row in unfiltered}),
                          "sha256": digest((unfiltered, reference)), "model_sha256": checkpoint, "device": args.device,
                          "precision": "fp32", "action_order": LABELS,
                          "unfiltered": raw_summary, "reference_scoped": scoped_summary,
                          "supported_in_both": {"actions": len(paired), "requests": len({row['request_id'] for row, _, _ in paired}),
                                                "unfiltered_correct": sum(row["label"] == raw for row, raw, _ in paired),
                                                "reference_scoped_correct": sum(row["label"] == scoped for row, _, scoped in paired)}},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
