"""Compare relative object binding with independent candidate scores on synthetic text."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, structural, summarize
from validate_crossed_evidence_relevance import digest
from validate_natural_rule_factors import (
    DEVELOPMENT, TRAIN, arm_summary, compose, conditional_metrics, labels, panel, passage_supervised,
)
from validate_task_evidence_mask import fit_relevance_scores


FRESH = (
    ("motors", "按适用说明确定这件电机复机前应读取哪个指示值。", ("磁环机", "松套机"),
     ("两款都在表格上，磁环机旁盖有执行戳，松套机旁只有询价号。", "两款都在表格上，松套机旁盖有执行戳，磁环机旁只有询价号。"),
     ("有效检修规程给磁环机指定了油压读数。", "有效检修规程给松套机指定了入口流量。"),
     "磁环机复机前看线圈温度为旧说明，已经撤销。"),
    ("terraces", "指出当前露台恢复封闭管理的时刻。", ("花池台", "木平台"),
     ("抄表本同时记着花池台和木平台，本次工单号写在花池台右侧。", "抄表本同时记着花池台和木平台，本次工单号写在木平台右侧。"),
     ("现行日程中花池台十九点恢复封闭。", "木平台按本期日程二十点恢复封闭。"),
     "花池台十八点恢复封闭的旧通知已过有效期。"),
    ("labels-return", "说明本批送回耗材应贴哪种编号。", ("导料盒", "收屑盒"),
     ("在导料盒、收屑盒两项下，实际退回数量只记在导料盒栏。", "在导料盒、收屑盒两项下，实际退回数量只记在收屑盒栏。"),
     ("导料盒按签发规则贴蓝字复验编号。", "收屑盒按签发规则贴红字回收编号。"),
     "原导料盒贴临时编号的要求已取消。"),
    ("stalls", "说明眼前铺位缴纳租期保证金的期限。", ("西厢位", "南门位"),
     ("西厢位这行已从预留移入正式台账，南门位一行留在预留页。", "南门位这行已从预留移入正式台账，西厢位一行留在预留页。"),
     ("西厢位生效租约要求四天内缴保证金。", "南门位生效租约要求六天内缴保证金。"),
     "曾写西厢位两天缴保证金的试版合同现在仅作底稿。"),
    ("printing", "说明本单制作后应带哪张签印凭据。", ("清样件", "彩印件"),
     ("本次收讫信息写在清样件下面，彩印件下面只有报价。", "本次收讫信息写在彩印件下面，清样件下面只有报价。"),
     ("清样件现行流程只需阅样回执。", "彩印件现行流程须带出机签条。"),
     "清样件曾要求色差表，原规定已经停止执行。"),
    ("signs", "确认这次制作的牌子应采用哪类卡扣。", ("会场牌", "柜门牌"),
     ("制单人把规格确认章盖在会场牌上，柜门牌未盖章。", "制单人把规格确认章盖在柜门牌上，会场牌未盖章。"),
     ("会场牌现在使用短卡扣。", "柜门牌当前采用套环卡扣。"),
     "以前写会场牌用弹片卡扣的图纸因为改版作废。"),
    ("kits-test", "核对这一套采集装置冲洗后需要放置多久。", ("浸泡筒", "分流管"),
     ("滤材清单虽然有两项，今天贴签入架的是浸泡筒，分流管还在外箱。", "滤材清单虽然有两项，今天贴签入架的是分流管，浸泡筒还在外箱。"),
     ("浸泡筒现在执行冲洗后静置四十分钟。", "分流管现行条款规定冲洗后静置二十分钟。"),
     "浸泡筒静置十分钟的原说明已作废。"),
    ("cards-test", "说明此次归档还需要附上哪个编号。", ("批签卡", "领料卡"),
     ("批签卡已归入当前档册，领料卡所在页只盖了临存章。", "领料卡已归入当前档册，批签卡所在页只盖了临存章。"),
     ("生效编目办法要求批签卡附工序编号。", "现行编目办法要求领料卡附库位编号。"),
     "批签卡曾附送达编号，旧办法本月已停用。"),
)


def stress_panel():
    cases = panel(FRESH)
    for family, task, options, choices, rules, withdrawn in FRESH:
        first, second = options
        variants = (
            ("explicitly_pending", None, [f"{first}和{second}两项都已经列在待定表，这一栏尚未落章。"]),
            ("conflicting_confirmations", None, list(choices)),
            ("repeated_confirmation", 0, [choices[0], choices[0]]),
            ("single_name_confirmation", 1, [f"盖了收讫戳的本次单据明确落在{second}名下。"]),
        )
        for variant, current, passages in variants:
            action = "clarify" if current is None else "skip"
            key = f"{family}:{variant}"
            cases.append({"id": key, "request_id": key, "family": family, "variant": variant, "task": task,
                          "options": options, "evidence": "\n".join([withdrawn, *passages, *rules]), "current": current,
                          "valid": (0, 1), "label": action, "expected_execution": "direct" if action == "skip" else action})
    return cases


def mark(passage, options):
    first, second = options
    return (passage.replace(first, "〔目标〕").replace(second, "〔对照〕"),
            passage.replace(first, "〔对照〕").replace(second, "〔目标〕"))


def neutral(passage, options):
    for option in options:
        passage = passage.replace(option, "〔对象〕")
    return passage


def training_passages():
    rows = []
    for _, _, options, choices, rules, withdrawn in TRAIN:
        first, second = options
        active = (*choices, f"最后签发的执行单登记为{first}。", f"最后签发的执行单登记为{second}。")
        inactive = (*rules, withdrawn, f"本次{first}和{second}都进了准备表，尚未确认处理哪条。",
                    f"从草案抄来的对象清单有{first}和{second}，审批暂未进行。")
        rows.extend((options, passage, index % 2) for index, passage in enumerate(active))
        rows.extend((options, passage, None) for passage in inactive)
    return rows


def fit_binding(encode):
    rows = training_passages()
    selected = np.asarray([current is not None for _, _, current in rows])
    evidence = encode([(neutral(passage, options), None) for options, passage, _ in rows])
    provides_selection = fit_relevance_scores(evidence, selected)
    pairs = [mark(passage, options) for options, passage, current in rows if current is not None]
    marked = encode([(text, None) for pair in pairs for text in pair]).reshape(len(pairs), 2, -1)
    delta = marked[:, 0] - marked[:, 1]
    first_wins = np.asarray([current == 0 for _, _, current in rows if current is not None])
    compare = fit_relevance_scores(np.concatenate((delta, -delta)), np.concatenate((first_wins, ~first_wins)))

    def predict(cases):
        sources = [(index, case["options"], passage) for index, case in enumerate(cases)
                   for passage in case["evidence"].splitlines() if any(option in passage for option in case["options"])]
        best = np.full((len(cases), 2), -np.inf)
        if not sources:
            return best
        neutral_features = encode([(neutral(passage, options), None) for _, options, passage in sources])
        choice_scores = provides_selection(neutral_features)
        marked_passages = encode([(text, None) for _, options, passage in sources for text in mark(passage, options)])
        marked_passages = marked_passages.reshape(len(sources), 2, -1)
        difference = marked_passages[:, 0] - marked_passages[:, 1]
        relative = (compare(difference) - compare(-difference)) / 2
        strengths = np.minimum(choice_scores[:, None], np.stack((relative, -relative), axis=1))
        for (index, options, passage), strength in zip(sources, strengths, strict=True):
            mentions = np.asarray([option in passage for option in options])
            strength = np.where(mentions & (strength != 0), strength, -np.inf)
            best[index] = np.maximum(best[index], strength)
        return best

    return predict, {"sha256": digest(rows), "source_examples": len(rows),
                     "selection_passages": int(selected.sum()), "relative_train_rows": 2 * len(pairs)}


def binding_slices(cases, scores):
    target, _ = labels(cases)
    predicted = scores >= 0
    unique = predicted.sum(axis=1)
    exact = (target == predicted).all(axis=1)
    decision_correct = np.where(target.any(axis=1), exact, unique != 1)
    groups = {}
    for name in sorted({case["variant"] for case in cases}):
        rows = np.asarray([case["variant"] == name for case in cases])
        groups[name] = {"requests": int(rows.sum()), "exact": int(exact[rows].sum()),
                        "correct_binding_decision": int(decision_correct[rows].sum()),
                        "no_supported_candidate": int((unique[rows] == 0).sum()),
                        "conflicting_candidates": int((unique[rows] == 2).sum())}
    return groups


def grouped_requests(cases, tokenizer):
    from laya.common import serialize_state

    families = sorted({case["family"] for case in cases})
    by_family = {family: [case for case in cases if case["family"] == family] for family in families}
    projected = []
    max_input = 0
    for size in (2, 4, 8):
        for index in range(8):
            key = f"mixed-{size}-{index}"
            rng = random.Random(digest(("grouped-relative-binding", key)))
            members = [rng.choice(by_family[family]) for family in rng.sample(families, size)]
            passages = [passage for case in members for passage in case["evidence"].splitlines()]
            rng.shuffle(passages)
            evidence = "\n".join(passages)
            texts = [case["task"] for case in members]
            content = request_text(texts, [])
            plan = structural(tokenizer, content, texts)
            state = [{"role": "user", "content": evidence}, {"role": "user", "content": content}]
            total_tokens = len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"])
            max_input = max(max_input, total_tokens)
            if total_tokens > 4096 or any(task["shared_context"] for task in plan["tasks"]):
                raise ValueError("Grouped request exceeded its context contract")
            for position, (case, task) in enumerate(zip(members, plan["tasks"], strict=True)):
                projected.append({**case, "id": f"{key}:{position}", "request_id": key, "task": task["text"],
                                  "evidence": evidence, "source_case_id": case["id"]})
    return projected, max_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train, seen, fresh = panel(TRAIN), panel(DEVELOPMENT), stress_panel()
    if len({row["id"] for row in [*train, *seen, *fresh]}) != len(train) + len(seen) + len(fresh):
        raise ValueError("Overlapping request IDs")
    if any(first in second or second in first for case in [*train, *seen, *fresh] for first, second in (case["options"],)):
        raise ValueError("Candidate-name marking requires two non-overlapping names")
    for key in ("family", "task"):
        partitions = [{normalized_state([{"role": "user", "content": row[key]}]) for row in cases}
                      for cases in (train, seen, fresh)]
        if any(first & second for index, first in enumerate(partitions) for second in partitions[index + 1:]):
            raise ValueError(f"Datasets overlap on {key}")
    model, tokenizer, model_sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    binding, training_summary = fit_binding(encode)
    results = {}
    for name, cases in (("previous_development", seen), ("fresh_development", fresh)):
        old_binding, proof, _ = passage_supervised(train, cases, encode)
        new_binding = binding(cases)
        flipped = binding([{**case, "options": case["options"][::-1]} for case in cases])
        if not np.array_equal(new_binding >= 0, flipped[:, ::-1] >= 0):
            raise ValueError("Selection changed when the same two options were reordered")
        targets, _ = labels(cases)
        results[name] = {"sha256": digest(cases), "families": len({case["family"] for case in cases}),
                         "requests": len(cases), "reference_actions": Counter(case["label"] for case in cases),
                         "independent_binding": conditional_metrics(cases, old_binding, proof),
                         "relative_binding": conditional_metrics(cases, new_binding, proof),
                         "independent_slices": binding_slices(cases, old_binding), "relative_slices": binding_slices(cases, new_binding),
                         "independent_actions": arm_summary(cases, compose(old_binding >= 0, proof >= 0)),
                         "relative_actions": arm_summary(cases, compose(new_binding >= 0, proof >= 0)),
                         "reference_binding_actions": arm_summary(cases, compose(targets, proof >= 0)),
                         "candidate_order_check_requests": len(cases)}
    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    mixed, max_tokens = grouped_requests(fresh, segmentation)
    independent, proof, _ = passage_supervised(train, mixed, encode)
    relative = binding(mixed)
    targets, _ = labels(mixed)
    results["grouped_fresh_requests"] = {"sha256": digest(mixed), "maximum_conversation_tokens": max_tokens,
                                         "requests": len({case["request_id"] for case in mixed}), "subtasks": len(mixed),
                                         "independent_actions": summarize(mixed, compose(independent >= 0, proof >= 0)),
                                         "relative_actions": summarize(mixed, compose(relative >= 0, proof >= 0)),
                                         "reference_binding_actions": summarize(mixed, compose(targets, proof >= 0))}
    report = {"scope": "synthetic development with supplied candidate names and passage boundaries; zero threshold; no serving changes",
              "training_panel_sha256": digest(train), "binding_training": training_summary,
              "weight_sha256": model_sha, "embedding_device": str(next(model.parameters()).device),
              "embedding_precision": "fp32", "fit_device": "cpu", "fit_precision": "fp64", "results": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
