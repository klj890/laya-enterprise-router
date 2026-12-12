"""Compare train-only context pairs to equally sized explicit-wording controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from context_pair_training import FAMILIES, training_rows
from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS, load_agent
from validate_contextual_readout import PAIR_CASES, pair_metrics, paired_rows
from validate_frozen_encoder import BATCH_SIZE, RIDGE_PENALTY, embed, fit_readout
from validate_lexical_routing import development_sets, score_predictions
from validate_text_baselines import fit_naive_bayes


PAIR_WEIGHT = 0.05
FRESH_CASES = (
    ("refund_credit", "按积分兑换退款准则判断这笔使用十个积分的订单能退回几个积分。",
     ("说明书只列客户提交了全额退货。积分准则需向档案室调取。", "retrieve", "retrieve"),
     ("客户全额退货。随单附准则，明确全额退货须全数退回积分。", "skip", "direct")),
    ("bench_operating_rule", "按仪器试用室的驻场规则判断远程值守是否足够。",
     ("试用室驻场规则全文随工单提交，评估开始后要有一人实体驻场。", "skip", "direct"),
     ("工单只记录计划远程值守，登记员未附试用室驻场规则。", "retrieve", "retrieve")),
    ("reader_inventory", "读一下这台门禁记录仪最新一条事件的时间。",
     ("当前位置装了旧款和新款记录仪，现场没有选本轮设备。", "clarify", "clarify"),
     ("工位界面已明确将新款记录仪设为当前设备，可读事件流水。", "skip", "live_tool")),
    ("round_assignment", "看一下该批次的最新抽检进度。",
     ("轮次标识已经解析为 PH-530，当班系统提供只读进度。", "skip", "live_tool"),
     ("交班备注有 PH-530 和 PH-531 两个批次，当前抽检没有指定批号。", "clarify", "clarify")),
    ("reception_status", "按内部访客须知核对该类来访人需要哪种证明。",
     ("临时维修人员与外单位参会人员都符合来访描述，接待台未确认本次类别。", "clarify", "clarify"),
     ("接待台已确认是临时维修人员。该楼访客须知正文在内部制度系统中。", "retrieve", "retrieve")),
    ("instrument_grade", "依据实验室工具借用手册查这档设备能否带离工作室。",
     ("申请所涉设备已登记为乙级，带离规定没有放进本单。", "retrieve", "retrieve"),
     ("档次字段留空，同时存在甲级和乙级两条可能登记。", "clarify", "clarify")),
)


def digest(item):
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def match_arms(paired, explicit, base, evaluation):
    groups = defaultdict(list)
    reference = [*base, *(row for items in evaluation.values() for row in items)]
    seen = {normalized_state(row["state"]) for row in reference}
    seen_families = {row["scenario_family_id"] for row in reference}
    if len({row["id"] for row in paired}) != len(paired) or {row["id"] for row in paired} & {row["id"] for row in reference}:
        raise ValueError("Training augmentation row identity overlaps")
    partition_digests = set()
    for arm in (paired, explicit):
        full = {normalized_state(row["state"]) for row in arm}
        if len(full) != len(arm) or full & seen:
            raise ValueError("Duplicate normalized inputs in training additions")
        partition_digests.add(digest(arm))
    metadata_keys = ("id", "request_id", "scenario_family_id", "label", "expected_execution", "split")
    for index, (left, right) in enumerate(zip(paired, explicit, strict=True)):
        if any(left[key] != right[key] for key in metadata_keys) or left["split"] != "train":
            raise ValueError("The matched training arms differ in identity, label, or partition")
        family = left["scenario_family_id"]
        one, two = left["projection_components"], right["projection_components"]
        if family in seen_families or one["shared"] != two["shared"]:
            raise ValueError("Family isolation or shared context mismatch")
        if left["projected_subtask_id"] == "subtask-1":
            if one["task"] == two["task"] or not two["task"].startswith(one["task"]):
                raise ValueError("The text cue must appear only in the explicit control")
            groups[family].append(index)
        elif left != right:
            raise ValueError("The fixed second task differs across arms")
    contrasts = []
    for family, indices in groups.items():
        first, second = indices
        one, two = paired[first], paired[second]
        if (one["label"] == two["label"] or one["projection_components"]["task"] != two["projection_components"]["task"]
                or one["projection_components"]["shared"] == two["projection_components"]["shared"]):
            raise ValueError(f"Invalid context contrast {family}")
        contrasts.append((len(base) + first, len(base) + second))
    if len(contrasts) != len(FAMILIES) or len(partition_digests) != 2:
        raise ValueError("Train-side contrast coverage differs")
    return contrasts


def measure(evaluation, predict):
    scores = {}
    for split, rows in evaluation.items():
        actions = predict(split, rows)
        report = score_predictions(rows, actions, group_by_request=split != "short")
        del report["predictions"]
        if split.endswith("pairs"):
            report["focus_pair_metrics"] = pair_metrics(rows, actions)
        scores[split] = report
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    agent = load_agent(args.model, args.device)
    corpora, evaluation, metadata = development_sets(agent.tok, augment=False)
    base = corpora["mixed"]
    evaluation["observed_pairs"] = paired_rows(agent.tok)
    evaluation["fresh_pairs"] = paired_rows(agent.tok, cases=FRESH_CASES)
    paired = training_rows(agent.tok, explicit=False)
    explicit = training_rows(agent.tok, explicit=True)
    contrasts = match_arms(paired, explicit, base, evaluation)
    base_features = embed(agent, base)
    eval_features = {name: embed(agent, rows) for name, rows in evaluation.items()}
    with (args.model / "model.safetensors").open("rb") as weights:
        model_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    report = {"scope": "synthetic train-only intervention; old development and new authored pairs; no calibration or test",
              "device": str(agent.device), "encoder_precision": "fp32", "readout_device": "cpu", "readout_precision": "fp64",
              "checkpoint_sha256": model_hash, "embedding_batch_size": BATCH_SIZE,
              "ridge_penalty": RIDGE_PENALTY, "contrast_weight": PAIR_WEIGHT, "base_train_rows": len(base),
              "added": {"subtasks": len(paired), "requests": len({row["request_id"] for row in paired}),
                        "families": len(contrasts), "label_counts": Counter(row["label"] for row in paired),
                        "expected_execution": Counter(row["expected_execution"] for row in paired),
                        "paired_sha256": digest(paired), "explicit_control_sha256": digest(explicit)},
              "evaluation": {"observed_pairs_sha256": digest(PAIR_CASES), "fresh_pairs_sha256": digest(FRESH_CASES)},
              **metadata, "ridge": {}, "lexical": {}}
    for arm, additional in (("base", []), ("paired", paired), ("explicit_control", explicit)):
        rows = [*base, *additional]
        vectors = np.concatenate((base_features, embed(agent, additional))) if additional else base_features
        for pair_loss in ((False, True) if additional else (False,)):
            name = f"{arm}_pair_loss" if pair_loss else arm
            readout = fit_readout(vectors, rows, pairs=contrasts if pair_loss else (), pair_weight=PAIR_WEIGHT)
            report["ridge"][name] = measure(evaluation, lambda split, _: [
                LABELS[label] for label in readout(eval_features[split]).argmax(axis=1)
            ])
        lexical = fit_naive_bayes(rows)
        report["lexical"][arm] = measure(evaluation, lambda _, inputs: [lexical(row["state"]) for row in inputs])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
