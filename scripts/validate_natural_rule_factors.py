"""Fit and replay natural-text probes for object binding and rule sufficiency."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import natural_rows, summarize
from validate_crossed_evidence_relevance import digest
from validate_frozen_encoder import RIDGE_PENALTY, fit_readout
from validate_task_evidence_mask import fit_relevance_scores


# One task, two candidate targets, alternative selection statements, currently
# effective rules for each target, and one withdrawn rule for the first target.
TRAIN = (
    ("cabinets", "查这批端子柜现行点检天数。", ("静电柜", "隔离柜"),
     ("从静电柜和隔离柜中已登记静电柜，隔离柜留待下批。", "隔离柜的入库单已确认，静电柜单据待下批再办。"),
     ("当前点检表给静电柜安排三天复检。", "在用手册写明隔离柜每四天点检。"),
     "作废的上一期表仍写静电柜一天点检。"),
    ("tags", "给出本次工牌换发应交几张照片。", ("访客牌", "临时牌"),
     ("接待单确定换发访客牌。临时牌属于之后的业务。", "本次按临时牌受理，访客牌仍在下一批队列。"),
     ("生效换发口径是访客牌提交两张照片。", "临时牌换发现在只收一张照片。"),
     "早已停用的登记纸说访客牌换发曾经交四张照片。"),
    ("dining", "确定这次报餐几点停止录入。", ("班后餐", "培训餐"),
     ("当班登记落在班后餐，培训餐由另一组负责。", "班后餐记账本已收起，正在录入的单据是培训餐。"),
     ("班后餐目前在十七点停收登记。", "现行培训餐登记开放到十五点。"),
     "班后餐旧告示曾以十四点为报餐停止时间，现在已撤下。"),
    ("batches", "按签发条款给出该批材料的收货数量上限。", ("纸垫批", "麻垫批"),
     ("纸垫批已填入入库记录，麻垫批尚未提交报验。", "入库记录归到麻垫批。纸垫批单据尚未提交。"),
     ("纸垫批的有效条款限收八十件。", "在效条款限麻垫批收五十件。"),
     "限纸垫批二十件的旧条款已由归档员标记废止。"),
    ("libraries", "找出这批借用资料最迟哪天应回馆。", ("影印册", "挂图"),
     ("借用回执确认影印册已领取，挂图申请未处理。", "实际领取挂图，影印册未出库。"),
     ("影印册现行借期是十五天。", "挂图按当前办法必须十天内回馆。"),
     "停行的影印册办法是七天返馆。"),
    ("looms", "核对这个工位临时停机时先断哪一路供气。", ("导向座", "托纱座"),
     ("本次工位是导向座，托纱座是另一张运维单。", "导向座留给下次。本次运维单指托纱座。"),
     ("导向座当前停机顺序写明先断东侧供气。", "托纱座的有效停机卡要求先断西侧供气。"),
     "标有作废章的导向座停机卡要求先断北侧。"),
    ("seals", "查看这套印章借出需由谁登记。", ("业务章", "档案章"),
     ("业务章单据已被受理，档案章单据在旁供比对。", "档案章单据已被受理，业务章单据在旁供比对。"),
     ("生效要点说业务章由值班前台登记。", "档案章必须由库房助理登记，条款已生效。"),
     "业务章原由场务登记，原要求已取消。"),
    ("paths", "按内部分区指引找这条路线的复核岗。", ("滨江线", "钟楼线"),
     ("钟楼线是备选，派工已选滨江线。", "滨江线是备选，派工已选钟楼线。"),
     ("滨江线有效分区卡指定水务组复核。", "钟楼线生效指引指定现场班长复核。"),
     "规定滨江线由园务复核的说明已废止。"),
)

DEVELOPMENT = (
    ("meters", "给出本次表计贴封签前要进行的检查。", ("双刻度表", "直读表"),
     ("直读表保留在候选栏，双刻度表所在行的受理章已经盖好。", "双刻度表保留在候选栏，直读表所在行的受理章已经盖好。"),
     ("新版检验卡把双刻度表贴封签的前置检查定为回零。", "新版检验卡把直读表贴封签的前置检查定为压力保持。"),
     "旧卡规定双刻度表贴封签前查看外壳。旧卡仅留档，现已失效。"),
    ("reservations", "按本次预订的适用条款说明保留时长。", ("走廊席", "窗侧席"),
     ("票根抄录中两种席位都在，走廊席有本次付款凭证，窗侧席没有。", "票根抄录中两种席位都在，窗侧席有本次付款凭证，走廊席没有。"),
     ("在用预订条款将走廊席保留二十分钟。", "在用预订条款将窗侧席保留一小时。"),
     "走廊席保留十分钟的旧通知已经撤销。"),
    ("service", "核对本次送修的周转时间。", ("外罩件", "固定件"),
     ("维修回执以外罩件为已受理件，固定件还未送抵。", "维修回执以固定件为已受理件，外罩件还未送抵。"),
     ("签发中的维修单给外罩件三天周转。", "签发中的维修单给固定件两天周转。"),
     "曾给外罩件五天周转的旧维修单不能继续使用。"),
    ("kits", "确定这次包件返库应使用的颜色标记。", ("设备包", "演示包"),
     ("出库记录中演示包一行被划掉，设备包条码已经过账。", "出库记录中设备包一行被划掉，演示包条码已经过账。"),
     ("设备包返库时目前用紫色标记。", "演示包返库时目前用白色标记。"),
     "旧版本曾给设备包配红色标记，这条规定已经失效。"),
    ("refunds", "说明这笔申请退款所需的单据。", ("换课单", "停课单"),
     ("业务台只收了换课单，旁边的停课单没有提交。", "业务台只收了停课单，旁边的换课单没有提交。"),
     ("换课单按有效办法退款时需原试听凭证。", "停课单按有效办法退款时需收费确认凭证。"),
     "已作废的换课单退款材料表曾要求附纸质课表。"),
    ("stands", "给出本次展台当天恢复开放的时刻。", ("左展台", "右展台"),
     ("测电签注显示左展台已交接，右展台仍在维护。", "测电签注显示右展台已交接，左展台仍在维护。"),
     ("左展台当前执行的安排写明十五点恢复。", "右展台当前执行的安排写明十六点恢复。"),
     "旧表内左展台十四点恢复的安排已被划销。"),
    ("trucks", "查询眼前车辆收斗前要在哪处登记。", ("园内车", "跨区车"),
     ("完工确认的车型是园内车，跨区车一栏被更正为候选。", "完工确认的车型是跨区车，园内车一栏被更正为候选。"),
     ("园内车依当前细则需去计量棚做收斗登记。", "跨区车依当前细则需去出入岗做收斗登记。"),
     "园内车在站台收斗登记是已结束的试行规定。"),
    ("labels", "按该批卡片的当前标准确定应印刷的日期格式。", ("展签卡", "借阅卡"),
     ("收据附着展签卡的打样，借阅卡尚未进入打样环节。", "收据附着借阅卡的打样，展签卡尚未进入打样环节。"),
     ("已施行的展签卡日期样式是月和日。", "已施行的借阅卡日期样式是年和月。"),
     "已经停行的展签卡样式曾只印年份。"),
)

VARIANTS = (("both_first", 0, (0, 1)), ("both_second", 1, (0, 1)),
            ("first_rule_first", 0, (0,)), ("first_rule_second", 1, (0,)),
            ("second_rule_first", 0, (1,)), ("second_rule_second", 1, (1,)),
            ("unselected", None, (0, 1)), ("withdrawn_only", 0, ()))


def panel(families):
    cases = []
    for family, task, options, choices, rules, withdrawn in families:
        for variant, current, valid in VARIANTS:
            # The invalid rule survives every intervention, including when a
            # valid rule for the same object is removed.
            passages = [withdrawn, *(rules[index] for index in valid)]
            if current is not None:
                passages.append(choices[current])
            random.Random(digest((family, "passage-order"))).shuffle(passages)
            action = "clarify" if current is None else "skip" if current in valid else "retrieve"
            key = f"{family}:{variant}"
            cases.append({"id": key, "request_id": key, "family": family, "variant": variant, "task": task,
                          "options": options, "evidence": "\n".join(passages), "current": current, "valid": valid,
                          "label": action, "expected_execution": "direct" if action == "skip" else action})
    return cases


def conditional_inputs(cases):
    return [(f"{case['task']} 核对对象：{option}。", case["evidence"])
            for case in cases for option in case["options"]]


def compose(selection, proof):
    actions = []
    for chosen, rules in zip(selection, proof, strict=True):
        indices = np.flatnonzero(chosen)
        actions.append("clarify" if len(indices) != 1 else "skip" if rules[indices[0]] else "retrieve")
    return actions


def binary(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {"positive_correct": int((actual & predicted).sum()), "positive": int(actual.sum()),
            "negative_correct": int((~actual & ~predicted).sum()), "negative": int((~actual).sum())}


def labels(cases):
    return (np.asarray([[case["current"] == index for index in range(2)] for case in cases]),
            np.asarray([[index in case["valid"] for index in range(2)] for case in cases]))


def marked_passages(cases):
    rows = []
    for row_index, case in enumerate(cases):
        for option_index, option in enumerate(case["options"]):
            other = case["options"][1 - option_index]
            for passage in case["evidence"].splitlines():
                if option in passage:
                    marked = passage.replace(option, "〔目标〕").replace(other, "〔对照〕")
                    rows.append((row_index, option_index, passage, marked))
    return rows


def passage_supervised(train, development, encode):
    train_rows, dev_rows = marked_passages(train), marked_passages(development)
    training_passages = {family: (choices, rules) for family, _, _, choices, rules, _ in TRAIN}
    selection_labels, rule_labels = [], []
    for row_index, option_index, passage, _ in train_rows:
        source = train[row_index]
        choices, rules = training_passages[source["family"]]
        selection_labels.append(option_index == source["current"] and passage == choices[option_index])
        rule_labels.append(option_index in source["valid"] and passage == rules[option_index])
    train_features, dev_features = (encode([(marked, None) for _, _, _, marked in rows])
                                    for rows in (train_rows, dev_rows))
    predictions = []
    for targets in (selection_labels, rule_labels):
        scores = fit_relevance_scores(train_features, np.asarray(targets))(dev_features)
        best = np.full((len(development), 2), -np.inf)
        for (row_index, option_index, _, _), score in zip(dev_rows, scores, strict=True):
            best[row_index, option_index] = max(best[row_index, option_index], score)
        predictions.append(best)
    selection_scores, rule_scores = predictions
    return selection_scores, rule_scores, {"training_pairs": len(train_rows), "development_pairs": len(dev_rows)}


def conditional_metrics(cases, scores, rules):
    targets, valid_rules = labels(cases)
    known = targets.any(axis=1)
    selections, proofs = scores >= 0, rules >= 0
    selection_exact = (selections == targets).all(axis=1)
    active_ranking = (np.where(targets, scores, -np.inf).max(axis=1)
                      > np.where(targets, -np.inf, scores).max(axis=1))
    swaps = np.asarray([case["variant"] in {"both_first", "both_second"} for case in cases])
    withdrawal = np.asarray([case["variant"] == "withdrawn_only" for case in cases])
    return {"binding": binary(targets, selections), "rules": binary(valid_rules, proofs),
            "selected_exact_when_object_known": int(selection_exact[known].sum()),
            "active_ranked_first_when_known": int(active_ranking[known].sum()),
            "same_rules_both_object_swaps_ranked_correctly": int(active_ranking[swaps].reshape(-1, 2).all(axis=1).sum()),
            "known_objects": int(known.sum()), "unknown_object_none_selected": int(selection_exact[~known].sum()),
            "unknown_objects": int((~known).sum()),
            "withdrawn_only_active_object_rejected": int((~proofs[withdrawal, 0]).sum()),
            "withdrawn_only_requests": int(withdrawal.sum())}


def action_predictors(features, rows):
    actions = np.asarray([row["label"] for row in rows])
    bound = actions != "clarify"
    clear = fit_relevance_scores(features, bound)
    sufficient = fit_relevance_scores(features[bound], actions[bound] == "skip")
    flat = fit_readout(features, rows)
    return flat, clear, sufficient


def action_arms(rows, features, predictors):
    flat, clarity, sufficiency = predictors
    clear = clarity(features) >= 0
    sufficient = sufficiency(features) >= 0
    expected = np.asarray([row["label"] for row in rows])
    expected_clear = expected != "clarify"
    return {
        "flat": [LABELS[index] for index in flat(features).argmax(axis=1)],
        "factors": np.where(clear, np.where(sufficient, "skip", "retrieve"), "clarify").tolist(),
    }, {"object_resolved": binary(expected_clear, clear),
        "sufficient_given_reference_object": binary(expected[expected_clear] == "skip", sufficient[expected_clear])}


def arm_summary(rows, outputs):
    by_variant = {}
    for variant in {row["variant"] for row in rows}:
        pairs = [(row, choice) for row, choice in zip(rows, outputs, strict=True) if row["variant"] == variant]
        by_variant[variant] = sum(row["label"] == choice for row, choice in pairs)
    return {**summarize(rows, outputs), "correct_by_variant": dict(sorted(by_variant.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train, development = panel(TRAIN), panel(DEVELOPMENT)
    for key in ("family", "task", "evidence"):
        train_values, dev_values = ({normalized_state([{"role": "user", "content": row[key]}]) for row in cases}
                                    for cases in (train, development))
        if train_values & dev_values:
            raise ValueError(f"Train and development overlap on {key}")
    train_passages, development_passages = ({normalized_state([{"role": "user", "content": passage}])
                                             for row in cases for passage in row["evidence"].splitlines()}
                                            for cases in (train, development))
    if train_passages & development_passages:
        raise ValueError("Train and development share a passage")
    for cases in (train, development):
        if len({row["id"] for row in cases}) != len(cases):
            raise ValueError("Duplicate family and variant")
    # Compare all configurations in the same fixed frozen feature space.
    model, tokenizer, model_sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(inputs):
        return encoded(model, tokenizer, inputs, cache, args.device, limit)

    features_train, features_dev = (encode([(case["task"], case["evidence"]) for case in cases])
                                    for cases in (train, development))
    predictors = action_predictors(features_train, train)
    actions, action_probes = action_arms(development, features_dev, predictors)
    target_train, rules_train = labels(train)
    target_dev, rules_dev = labels(development)
    conditional_train, conditional_dev = (encode(conditional_inputs(cases)) for cases in (train, development))
    selection_scores = fit_relevance_scores(conditional_train, target_train.ravel())(conditional_dev).reshape(-1, 2)
    rule_scores = fit_relevance_scores(conditional_train, rules_train.ravel())(conditional_dev).reshape(-1, 2)
    selections, proofs = selection_scores >= 0, rule_scores >= 0
    actions.update({"conditional": compose(selections, proofs),
                    "reference_selection": compose(target_dev, proofs), "reference_rules": compose(selections, rules_dev)})
    if compose(target_dev, rules_dev) != [row["label"] for row in development]:
        raise ValueError("Reference object and rule labels did not reproduce reference actions")
    passage_selection, passage_rules, passage_inputs = passage_supervised(train, development, encode)
    actions.update({"passage_supervised": compose(passage_selection >= 0, passage_rules >= 0),
                    "passage_reference_selection": compose(target_dev, passage_rules >= 0),
                    "passage_reference_rules": compose(passage_selection >= 0, rules_dev)})

    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    natural_unfiltered, natural_reference = natural_rows(segmentation)
    natural = {}
    for name, rows in (("unfiltered", natural_unfiltered), ("reference_scoped", natural_reference)):
        # The prior panel has no enumerated candidate targets. Use its last
        # line as the task and the remaining text as the evidence for joint BERT.
        pairs = [tuple(reversed(row["state"][-1]["content"].rsplit("\n", 1))) for row in rows]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("Missing task or source for prior natural control")
        relevant_rows, probes = action_arms(rows, encode(pairs), predictors)
        natural[name] = {"probes": probes, "actions": {arm: summarize(rows, outputs) for arm, outputs in relevant_rows.items()}}
    report = {"scope": "synthetic development; enumerated candidate inputs for binding; no calibration or real traffic",
              "training": {"sha256": digest(train), "families": len(TRAIN), "requests": len(train)},
              "development": {"sha256": digest(development), "families": len(DEVELOPMENT), "requests": len(development),
                              "gold_actions": Counter(row["label"] for row in development)},
              "prior_natural_inputs_sha256": digest((natural_unfiltered, natural_reference)),
              "model_sha256": model_sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "fit_device": "cpu", "fit_precision": "fp64", "penalty": RIDGE_PENALTY, "binary_threshold": 0.0,
              "action_probes": action_probes,
              "conditional_probes": conditional_metrics(development, selection_scores, rule_scores),
              "passage_supervision": {**passage_inputs, **conditional_metrics(development, passage_selection, passage_rules)},
              "actions": {name: arm_summary(development, outputs) for name, outputs in actions.items()},
              "prior_natural": natural}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
