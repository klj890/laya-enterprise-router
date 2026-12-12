"""Confirm a frozen interaction readout on new changing and invariant synthetic pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from context_pair_training import training_rows
from enterprise_router.runtime import LABELS
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_context_pair_training import PAIR_WEIGHT, match_arms
from validate_contextual_linear import repeated_in_history
from validate_contextual_readout import paired_rows
from validate_frozen_encoder import RIDGE_PENALTY, fit_readout
from validate_lexical_routing import development_sets


CASES = (
    ("handover_window", "按受控货品交接规则判断周日是否可以交接。",
     ("附件包含正式生效条款，受控货品仅工作日办理交接。", "skip", "direct"),
     ("附件是另一类普通货品的规则，受控货品的正式条款还在知识库。", "retrieve", "retrieve")),
    ("tutorial_materials", "按照本校内训管理规定说说录播培训需要留存哪些材料。",
     ("公告只有课程简表，适用的内训留存规定没有附上。", "retrieve", "retrieve"),
     ("所附的是本校现行内训规定：录播须留存讲稿与签到表。", "skip", "direct")),
    ("replacement_fee", "按仓库置换工器具的规则核算这笔 86 元的差额是否得单独登记。",
     ("表格附签发条款，工器具差额达到 80 元时单独登记。", "skip", "direct"),
     ("表格包含差额 86 元，另外列出了报销规则，与置换登记口径无关。", "retrieve", "retrieve")),
    ("classroom_sensor", "看一下本次选中教室的当前用电量。",
     ("只读能耗页面已定位到木棉室的传感器。", "skip", "live_tool"),
     ("能耗页列出木棉室和水杉室，本单的会话对象为空。", "clarify", "clarify")),
    ("fleet_queue", "从车队面板取刚才那条线路当前排班车数。",
     ("车队面板显示四号线和五号线，刚才没有确认线路。", "clarify", "clarify"),
     ("上次会话明确指四号线，可用面板只读查询。", "skip", "live_tool")),
    ("printer_jobs", "读取当前要处理的那个打印队列的等待任务数。",
     ("统计台当前显示两个队列且选中的是 C08。", "skip", "live_tool"),
     ("统计台当前显示 C08 与 C09，负责人尚未指定本次选哪个。", "clarify", "clarify")),
    ("part_clearance", "按企业备件放行细则查该等级零件需要什么证明。",
     ("工单有 A 级和 B 级候选，等级字段未填。", "clarify", "clarify"),
     ("工单确认本批是 B 级，清单未附企业备件放行细则。", "retrieve", "retrieve")),
    ("guest_contract", "依据来访协议的内控规定查该类来访要经过哪个岗位。",
     ("本单已确定是外部讲师来访，内控规定不在当前材料。", "retrieve", "retrieve"),
     ("本单描述可以对应外部讲师或维护人员，目前类型未知且没有默认值。", "clarify", "clarify")),
    ("fixed_alert", "根据本条给出的数值 12 和 18 算差值。",
     ("旁边列出了一个没有提供正文的内部告警手册。", "skip", "direct"),
     ("附件现在附上完整告警手册，当前运算仍只针对给出的两个数字。", "skip", "direct")),
    ("fixed_translation", "把这里给出的原句『处理完成，等待签收』翻成英语。",
     ("行政台当前缺少这份工作的完整规范。", "skip", "direct"),
     ("行政台补齐了工作的现行规范全文。", "skip", "direct")),
    ("fixed_local_sensor", "从只读面板查西区 A9 设备的当前温度。",
     ("同一面板也列出了 A8 设备，A9 当前仍有可用传感器。", "skip", "live_tool"),
     ("西区最近归档了内部温控规定，A9 仍有实时传感器。", "skip", "live_tool")),
    ("irrelevant_manual", "查组织现行吊装作业的工单审批次序。",
     ("完整附上的是临时访客规范，吊装作业审批细则未给。", "retrieve", "retrieve"),
     ("仅给出吊装审批目录，没有正文，也没有审批次序。", "retrieve", "retrieve")),
    ("outside_minutes", "查内部会议纪要保密规定中向谁申请外发授权。",
     ("附录给出设备外发规则全文，会议纪要条款未附。", "retrieve", "retrieve"),
     ("附录改成了会议纪要条款的索引，仍没有条款正文。", "retrieve", "retrieve")),
    ("outdated_limit", "查询当前生效的公司返工准则里返工次数达到几次必须复检。",
     ("只有已经废止的旧版返工准则全文，当前版本需要去档案库。", "retrieve", "retrieve"),
     ("只有未批准的返工流程提案，生效文件没有提供。", "retrieve", "retrieve")),
    ("still_ambiguous", "按那个部门的规定确认这项活动是否需要备案。",
     ("两部门都负责类似活动，没有确认请求指哪一个。", "clarify", "clarify"),
     ("补充了其中一个部门的完整规定，但需求仍未选定部门，两者都可能适用。", "clarify", "clarify")),
    ("other_scope", "读取这批缺陷的最新登记数量。",
     ("目前有批次 J7 和 J8，未给本次选项。", "clarify", "clarify"),
     ("另有已明确提交的批次 J9，但当前请求仍只说这批缺陷，J7 与 J8 未选定。", "clarify", "clarify")),
)


def inspect_pairs(rows, choices):
    groups = defaultdict(list)
    for row, actual in zip(rows, choices, strict=True):
        if row["projected_subtask_id"] == "subtask-1":
            groups[row["scenario_family_id"]].append((row["label"], actual))
    by_type = {name: {"pairs": 0, "both_correct": 0, "predicted_action_changed": 0} for name in ("changing", "stable")}
    for observations in groups.values():
        (gold_a, actual_a), (gold_b, actual_b) = observations
        result = by_type["changing" if gold_a != gold_b else "stable"]
        result["pairs"] += 1
        result["both_correct"] += (gold_a, gold_b) == (actual_a, actual_b)
        result["predicted_action_changed"] += actual_a != actual_b
    return by_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    source = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, _, _ = development_sets(source, augment=False, include_components=True)
    base = corpora["mixed"]
    paired = training_rows(source, explicit=False)
    confirmation = paired_rows(source, cases=CASES)
    history = repeated_in_history(confirmation)
    contrasts = match_arms(paired, training_rows(source, explicit=True), base,
                           {"confirmation": confirmation, "history": history})
    rows = [*base, *paired]
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(inputs):
        return encoded(model, tokenizer, inputs, cache, args.device, limit)

    train = interaction_features([task_and_evidence(row) for row in rows], encode)
    current = interaction_features([task_and_evidence(row) for row in confirmation], encode)
    prior = interaction_features([task_and_evidence(row) for row in history], encode)
    if not np.array_equal(current, prior):
        raise ValueError("Equivalent user evidence should give identical features")
    results = {}
    for contrast in (False, True):
        predict = fit_readout(train, rows, pairs=contrasts if contrast else (), pair_weight=PAIR_WEIGHT)
        decisions = [LABELS[index] for index in predict(current).argmax(axis=1)]
        results["paired_loss" if contrast else "no_paired_loss"] = inspect_pairs(confirmation, decisions)
    report = {"scope": "new authored synthetic confirmation after initial diagnostic; no tuning on these cases",
              "model_sha256": sha, "device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "readout_device": "cpu", "readout_precision": "fp64", "train_rows": len(rows), "pair_weight": PAIR_WEIGHT,
              "ridge_penalty": RIDGE_PENALTY, "train_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False,
                                                                                          sort_keys=True).encode()).hexdigest(),
              "cases_sha256": hashlib.sha256(json.dumps(CASES, ensure_ascii=False).encode()).hexdigest(),
              "evaluated_focus_pairs": len(CASES), "history_features_identical": True, "results": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
