"""Compare joint, task-only, and separate-context readouts on matched development rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS, load_agent
from project_long_training import project
from validate_frozen_encoder import BATCH_SIZE, RIDGE_PENALTY, embed, fit_readout
from validate_lexical_routing import development_sets, score_predictions


# The focus task is identical in both variants. Only shared information changes.
PAIR_CASES = (
    ("archive_policy", "按青禾档案制度说一下未结案的投诉单应留存几年。",
     ("随单提供经核对的制度正文：未结案投诉单须保留五年。", "skip", "direct"),
     ("随单目录仅列出青禾档案制度名称，制度正文没有提供。", "retrieve", "retrieve")),
    ("oncall_policy", "依据夜间交接规定，说明接班人需要在哪个字段签字。",
     ("随单材料说明实际存在夜间交接规定，本次没有附该规定正文。", "retrieve", "retrieve"),
     ("已提供当前夜间交接规则原句：接班人须在『接收确认』字段签字。", "skip", "direct")),
    ("expense_rule", "按业务招待的报销制度判断这张 520 元的单据是否在免附说明的限额内。",
     ("随单有生效条款：业务招待超过 500 元须附说明。", "skip", "direct"),
     ("随单只有报销制度的页码和发文号，未提供业务招待限额。", "retrieve", "retrieve")),
    ("queue_selection", "读取当前所选服务的待处理任务数。",
     ("只读工作台当前所选服务是文稿交付；状态面板可查询。", "skip", "live_tool"),
     ("只读工作台有文稿交付和票据归集两个服务，当前两者都未选中。", "clarify", "clarify")),
    ("workspace_selection", "从监控面板取这个工作空间的正在运行的作业数。",
     ("面板有甲和乙两个工作空间，当前会话没有指定其中一个。", "clarify", "clarify"),
     ("当前用户在面板选中工作空间乙，作业状态只读。", "skip", "live_tool")),
    ("contract_scope", "用内部签署手册查一下该类型的合同由哪个岗位批准。",
     ("合同目前明确归为标准续约类，签署手册正文没有随单附上。", "retrieve", "retrieve"),
     ("选单上标准续约类和全新合作类均未选定，无法确定该项的合同类型。", "clarify", "clarify")),
    ("release_scope", "按内部发布规程核对这次发布要填写的审批单。",
     ("这次发布涉及两张待选工单，分别为紧急回滚和常规发版，目前未指定是哪一张。", "clarify", "clarify"),
     ("本轮处理的工单已确定为常规发版，内部发布规程正文没有附上。", "retrieve", "retrieve")),
    ("review_threshold", "套用本组织的质检复核制度，判断 3 次退回是否触发复核。",
     ("当前只提供了待判断记录和数量，未提供生效的质检复核门槛。", "retrieve", "retrieve"),
     ("已提供生效规则：退回达到三次就触发复核。", "skip", "direct")),
)
ANCHOR = "把给出的英文状态『Ready for review』译成中文。"
CONTEXT_SCALE = np.float32(1 / np.sqrt(2))


def paired_rows(tokenizer, *, cases=PAIR_CASES):
    rows = []
    for family, focus, *variants in cases:
        for variant, (shared, action, execution) in enumerate(variants):
            request_id = f"context-pair-{family}-{variant}"
            content = f"{shared}\n"
            subtasks = []
            for index, (task_text, gold, kind) in enumerate(((focus, action, execution), (ANCHOR, "skip", "direct")), 1):
                line = f"{index}. {task_text}"
                subtasks.append({"subtask_id": f"subtask-{index}", "text": task_text,
                                 "source_span": [len(content), len(content) + len(line)], "dependencies": [],
                                 "shared_constraints": [], "gold_action": gold, "expected_execution": kind})
                content += line + "\n"
            row = {"id": request_id, "request_id": request_id, "group_id": family, "scenario_family_id": family,
                   "conversation_id": request_id, "split": "validation", "domain": "supplemental",
                   "state": [{"role": "user", "content": content}], "subtasks": subtasks}
            rows.extend(project(row, "validation", tokenizer, include_components=True))
    return rows


def projected_views(rows):
    task_rows, context_rows, context_positions = [], [], []
    task_lookup, context_lookup = {}, {}
    task_positions = []
    for row in rows:
        components = row.get("projection_components")
        state = row["state"]
        shared = components["shared"] if components else ""
        if components:
            task = components["task"]
            if state[-1]["content"] != "\n".join(part for part in (shared, task) if part):
                raise ValueError(f"Projection cannot be reconstructed: {row['id']}")
            state = [*state[:-1], {"role": "user", "content": task}]
        identity = tuple((turn["role"], turn["content"]) for turn in state)
        if identity not in task_lookup:
            task_lookup[identity] = len(task_rows)
            task_rows.append({"state": state})
        task_positions.append(task_lookup[identity])
        if shared:
            if shared not in context_lookup:
                context_lookup[shared] = len(context_rows)
                context_rows.append({"state": [{"role": "user", "content": shared}]})
            context_positions.append((len(task_positions) - 1, context_lookup[shared]))
    return task_rows, task_positions, context_rows, context_positions


def features(agent, rows):
    joint = embed(agent, rows)
    task_rows, task_positions, context_rows, context_positions = projected_views(rows)
    task_only = embed(agent, task_rows)[task_positions]
    shared = np.zeros_like(task_only)
    split_task = task_only.copy()
    if context_positions:
        positions, contexts = zip(*context_positions, strict=True)
        shared[list(positions)] = embed(agent, context_rows)[list(contexts)] * CONTEXT_SCALE
        split_task[list(positions)] *= CONTEXT_SCALE
    return {"joint": joint, "task_only": task_only, "separate": np.concatenate((split_task, shared), axis=1)}, {
        "joint_rows": len(rows), "task_rows": len(task_rows), "shared_rows": len(context_rows),
        "tasks_with_shared_context": len(context_positions),
    }


def pair_metrics(rows, decisions):
    focus = {}
    for row, decision in zip(rows, decisions, strict=True):
        if row["projected_subtask_id"] == "subtask-1":
            focus.setdefault(row["scenario_family_id"], []).append((row["label"], decision))
    results = {}
    for family, outcomes in focus.items():
        if len(outcomes) != 2 or outcomes[0][0] == outcomes[1][0]:
            raise ValueError(f"Invalid context contrast: {family}")
        results[family] = {"gold": [a for a, _ in outcomes], "predicted": [p for _, p in outcomes],
                           "both_correct": all(a == p for a, p in outcomes),
                           "action_changed": outcomes[0][1] != outcomes[1][1]}
    return {"pairs": len(results), "both_correct": sum(row["both_correct"] for row in results.values()),
            "action_changed": sum(row["action_changed"] for row in results.values()), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    agent = load_agent(args.model, args.device)
    corpora, evaluation, metadata = development_sets(agent.tok, augment=True, include_components=True)
    rows = corpora["mixed_augmented"]
    evaluation["paired_context"] = paired_rows(agent.tok)
    seen = {normalized_state(row["state"]) for row in rows}
    if any(normalized_state(row["state"]) in seen for row in evaluation["paired_context"]):
        raise ValueError("A paired context case duplicates a training input")
    began = time.perf_counter()
    matrices, counts = features(agent, rows)
    inputs = {name: features(agent, partition) for name, partition in evaluation.items()}
    elapsed = time.perf_counter() - began
    with (args.model / "model.safetensors").open("rb") as model:
        checkpoint_hash = hashlib.file_digest(model, "sha256").hexdigest()
    report = {
        "scope": "train-only readouts; fixed development and authored context contrast, no calibration or blind evaluation",
        "checkpoint_sha256": checkpoint_hash, "device": str(agent.device), "encoder_precision": "fp32",
        "readout_device": "cpu", "readout_precision": "fp64", "request_weighted_ridge_penalty": RIDGE_PENALTY,
        "embedding_batch_size": BATCH_SIZE, "feature_seconds_all_views": elapsed, "encoded_rows": {
            "train": counts, **{name: data[1] for name, data in inputs.items()}},
        "context_pairs_sha256": hashlib.sha256(json.dumps(PAIR_CASES, ensure_ascii=False).encode()).hexdigest(),
        "feature_dimensions": {name: matrix.shape[1] for name, matrix in matrices.items()}, **metadata, "results": {},
    }
    train_sizes = {"mixed": len(rows) - metadata["augmentation"]["rows"], "mixed_augmented": len(rows)}
    for corpus, count in train_sizes.items():
        report["results"][corpus] = {}
        for view, matrix in matrices.items():
            readout = fit_readout(matrix[:count], rows[:count])
            sections = {}
            for name, partition in evaluation.items():
                decisions = [LABELS[index] for index in readout(inputs[name][0][view]).argmax(axis=1)]
                stats = score_predictions(partition, decisions, group_by_request=name != "short")
                del stats["predictions"]
                if name == "paired_context":
                    stats["focus_pair_metrics"] = pair_metrics(partition, decisions)
                    if view == "task_only" and stats["focus_pair_metrics"]["action_changed"]:
                        raise ValueError("Identical task-only examples received different decisions")
                sections[name] = stats
            report["results"][corpus][view] = sections
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
