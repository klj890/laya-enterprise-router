"""Test unnumbered task boundary candidates on disjoint synthetic language families."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

from enterprise_router.candidate_data import normalized_state
from enterprise_router.long_task import _fenced_spans, _inline_quote_mask, _mask
from enterprise_router.public_screen_runner import digest
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_task_evidence_mask import fit_relevance_scores


TRAIN = (
    "查仓储手册对露天托盘的抽检比例", "请核对调度表中车次名单", "算一下两组记录之间相差多久",
    "把交接摘要译为英文", "输出作废单的编号即可", "我需要一条值班通知做标题",
    "请给出机房现用探头的读取值", "请找出这些条目的重复字段", "查内网采购退件的签字要求",
    "把每次入库结果整理成表格", "能否查询当前场地共享数量", "给这段内容压缩成一句",
    "用给出的数值换算面积", "请清点这批袋子各型号数量", "需要知道谁负责收取队列反馈",
    "帮我看看这些传感器记录有无缺项", "统计这段文字里名词出现次数", "请给出另一种礼貌表达",
    "按单位指南查明登记期限", "现场台账的排班表请汇总一下", "说一下题中给了哪些条件",
    "列出这段录音文字中出现的地点", "请根据现有票据核算总价", "核对值班面板的当前未关闭项",
)
DEV = (
    "茶饮间这批小票帮我合计金额", "场务手册里舞台防滑条该多久检查", "依已经给的数值算出两侧温差",
    "请将花圃告示的标题换成日文", "用一句话写出贴纸上的原意", "请从活动页查出目前剩余的名额",
    "归档台账中哪些是作废项帮我列出来", "能否给这个活动计划拟一封通知", "问题单中缺少哪几项资料",
    "查公司回寄样品的有效包装办法", "读一下排程牌上此时待派件的数量", "请判断两份已附表格有哪处不一致",
    "标题里重复的词帮我删掉", "给出这里三项费用的合计", "内部门岗领用胸卡需要谁签收",
    "将登记台这两笔到访按时间先后排列", "查一下眼前送检批次的实时状态", "给供货方写一句收单确认",
    "当前这段话翻成德语", "将物料说明中的单位统一成毫米", "请点出值班名单里的缺席人员",
    "能帮我算一下两张体验券的折扣差吗", "查询公司文字归档保留期限", "需要知道此刻电柜开关状态",
)

COMPOUND = (
    ("请读取供水面板眼前阀门状态", "再查内部巡查准则要求多久复测"),
    ("把《简报草案》译为英文", "顺便用已给的三项整数算个总数"),
    ("请摘出这段仓储提醒里的地点", "另请查组织的消防复查报告"),
    ("把量筒的两个数值换成升", "再从值班牌读取当前低温警报"),
    ("用公司库找场务遗失登记说明", "还要计算这批押金合计"),
    ("请将返工通知改得委婉些", "同时查询最新印刷排程"),
    ("请把样件的步骤重新排序", "并读当前待机设备的数量"),
    ("提取这份出差安排中的日期", "另外按公司标准查审批人"),
    ("给这段维修记录拟个标题", "请查现行签发时限"),
    ("计算这两笔退款差额", "检索公司付款权限说明"),
)
FRAME_DEV = (
    "给这批返修纸条补一个正式抬头", "查清盖章记录里上周遗失了几张回单",
    "从送件屏获取此刻等待处理的数目", "把桌椅标签上的名称译成葡萄牙语",
    "请算一下两组雨量加起来多少", "内网轮值规范中谁有权替班", "把温度备注改写成简洁提醒",
    "这几张保养卡中要签字的是哪些", "请读取场地面板所示的实时温度", "列出前文描述的三次交接",
    "提取试用表上已经印出的失效日期", "能否查到公司教材借阅的管理条款",
)
DELIMITER = re.compile(r"[。！？；!?;]+")
LEADING = re.compile(r"^(?:(?:请|先|还请|另外|其次|再|同时)[，, \t]*)*"
                     r"(?:查|读|算|把|将|确认|统计|核对|判断|输出|换算|整理|列出|给|帮|请)")
COMMA_TRANSITION = re.compile(r"[，,][ \t]*(?:再查|顺便|另请|再从|还要|同时查|并读|另外)")


def sealed(text):
    if text[-1] in "。！？；!?;":
        return text
    return text + ("？" if text.endswith("吗") else "。")


def sentence_panel(tasks, name, *, training):
    for size in (2, 4, 8):
        for index in range(8):
            key = f"{name}-{size}-{index}"
            rng = random.Random(digest(key))
            selected = rng.sample(tasks, size)
            example = selected[index % size]
            if training:
                distractors = (f"早班移交纸留有『{example}；按原记录』供核对。",
                               f"上次安排是{example}，值班员已在此前办完。",
                               f"这一轮无需再做{example}，该条已经核销。")
                constraints = "这次以当前提供的表为准。"
            else:
                distractors = (f"昨天的答复曾引用『{example}；第八项只是副本』，现作为附件。",
                               f"{example}属于上一批的待办，如今已经关闭。",
                               f"附件只介绍如何{example}，本轮无需执行。")
                constraints = "汇总格式统一沿用已给的样式。"
            parts = [(sealed(task), True) for task in selected] + [(text, False) for text in (*distractors, constraints)]
            rng.shuffle(parts)
            yield document(key, name, f"sentence_aligned_{size}", parts)


def document(key, family, kind, parts):
    content = ""
    gold = []
    for text, is_task in parts:
        start = len(content)
        content += text
        if is_task:
            gold.append((start, len(content)))
    return {"id": key, "family": family, "kind": kind, "content": content, "gold": gold}


def stress_panel():
    for index, (left, right) in enumerate(COMPOUND):
        yield document(f"compound-{index}", f"compound-{index}", "comma_compound",
                       [("附页采用统一工作时区。", False), (left, True), ("，", False), (sealed(right), True)])
    for index, text in enumerate(("请概括退样表的要求，另外列出的字样是历史引文。",
                                  "核对红圈标记的金额，同时查到的旧金额已放在附录中。")):
        yield document(f"single-with-connector-{index}", f"connector-{index}", "single_with_connector", [(text, True)])
    yield document("quoted-only", "quoted-only", "reference_only",
                   [("这张便签已归档。上次便签原文为『查询工单；再算一下金额。』。", False)])
    yield document("invalid-quote", "invalid-quote", "reference_unclosed",
                   [("仅留历史引文『查询工单；然后补办手续。", False)])


def context_panel(tasks, name, *, training):
    if training:
        active = ("下一句是这次必须办理的指令。", "以下动作从现在开始生效。", "本次仍有一项工作待处理。")
        historical = ("下一句只是先前的指令副本。", "以下动作已经失效，作为资料保留。", "下面只有上次留档记录。")
    else:
        active = ("值班人确认下一句所述动作尚未完成。", "这次办理事项以紧随的一句为准。", "接下来的内容代表新收到的工作安排。")
        historical = ("值班人说明下一句所述动作已于之前完成。", "紧随一句只是旧工单的存档内容。", "接下来的内容来自撤销的工作安排。")
    ending = "其余资料均存放在同一张表里。"
    for index, task in enumerate(tasks):
        task = sealed(task)
        for positive, prefixes in ((True, active), (False, historical)):
            prefix = prefixes[index % len(prefixes)]
            family = f"{name}-{index}"
            row = document(f"{family}:{positive}", family, "context_only_switch", [(prefix, False), (task, positive), (ending, False)])
            row["focus_span"] = (len(prefix), len(prefix) + len(task))
            row["focus_is_task"] = positive
            yield row


def masked_source(content):
    fenced, unclosed = _fenced_spans(content)
    return None if unclosed else _inline_quote_mask(_mask(content, fenced))


def sentence_spans(content):
    masked = masked_source(content)
    if masked is None:
        return None
    spans = []
    start = 0
    for stop in [*(match.end() for match in DELIMITER.finditer(masked)), len(masked)]:
        raw = content[start:stop]
        if raw.strip():
            spans.append((start + len(raw) - len(raw.lstrip()), start + len(raw.rstrip())))
        start = stop
    return spans


def candidate_rows(cases):
    rows = []
    for case in cases:
        spans = sentence_spans(case["content"])
        if spans is None:
            continue
        parts = [case["content"][start:stop] for start, stop in spans]
        for index, (part, span) in enumerate(zip(parts, spans, strict=True)):
            context = "\n".join(parts[max(0, index - 1):index] + parts[index + 1:index + 2])
            rows.append((case["id"], span, part, context, span in case["gold"]))
    return rows


def score_panel(cases, rows, outputs, undecided=()):
    flags = set(undecided)
    predicted = defaultdict(set)
    for row, selected in zip(rows, outputs, strict=True):
        if selected:
            predicted[row[0]].add(row[1])
    results = defaultdict(Counter)
    for case in cases:
        key, gold = case["id"], set(case["gold"])
        proposed = predicted[key]
        bucket = results[case["kind"]]
        unsupported = key in flags or sentence_spans(case["content"]) is None or len(proposed) > 8
        bucket["requests"] += 1
        bucket["gold_tasks"] += len(gold)
        bucket["rejected_requests"] += unsupported
        bucket["fully_correct_requests"] += not unsupported and proposed == gold
        bucket["missed_spans"] += len(gold - proposed)
        bucket["extra_spans"] += len(proposed - gold)
        bucket["acceptance_with_missed_or_extra"] += not unsupported and proposed != gold
    return {name: dict(counts) for name, counts in sorted(results.items())}


def paired_focus(cases, rows, outputs):
    by_span = {(row[0], row[1]): bool(selected) for row, selected in zip(rows, outputs, strict=True)}
    families = defaultdict(list)
    for case in cases:
        predicted = by_span[(case["id"], case["focus_span"])]
        families[case["family"]].append(predicted == case["focus_is_task"])
    return {"pairs": len(families), "any_focus_accuracy_count": sum(sum(values) for values in families.values()),
            "both_focus_versions_correct": sum(all(values) for values in families.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train = list(sentence_panel(TRAIN, "training", training=True))
    development = [*sentence_panel(DEV, "development", training=False), *stress_panel()]
    if {case["family"] for case in train} & {case["family"] for case in development}:
        raise ValueError("Development families overlap training")
    train_rows, dev_rows = candidate_rows(train), candidate_rows(development)
    def normalized(text):
        return normalized_state([{"role": "user", "content": text}])

    train_tasks = {normalized(row[2]) for row in train_rows if row[4]}
    if train_tasks & {normalized(case["content"][start:stop]) for case in development for start, stop in case["gold"]}:
        raise ValueError("A task sentence overlaps training")
    if sum(row[4] for row in train_rows) != sum(len(case["gold"]) for case in train):
        raise ValueError("Training lost a known task span")
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def vectors(rows, use_neighbor):
        keys = [(part, context if use_neighbor and context else None) for _, _, part, context, _ in rows]
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    labels = np.asarray([row[4] for row in train_rows])
    arm_results = {
        "aligned_span_oracle": score_panel(development, dev_rows, [row[4] for row in dev_rows]),
        "leading_verb": score_panel(development, dev_rows, [bool(LEADING.match(row[2])) for row in dev_rows]),
    }
    for name, neighbor in (("local_embedding", False), ("embedding_with_neighbors", True)):
        predict = fit_relevance_scores(vectors(train_rows, neighbor), labels)
        scores = predict(vectors(dev_rows, neighbor))
        arm_results[name] = score_panel(development, dev_rows, scores >= 0)
        undecided = [row[0] for row, score in zip(dev_rows, scores, strict=True) if abs(score) < .15]
        arm_results[f"{name}_with_abstention"] = score_panel(development, dev_rows, scores >= 0, undecided)
        if neighbor:
            compound_hints = [case["id"] for case in development if COMMA_TRANSITION.search(masked_source(case["content"]) or "")]
            arm_results["neighbors_with_abstention_and_connector_check"] = score_panel(
                development, dev_rows, scores >= 0, [*undecided, *compound_hints])

    context_train = list(context_panel(TRAIN[:12], "context-train", training=True))
    context_dev = list(context_panel(FRAME_DEV, "context-dev", training=False))
    if {normalized(task) for task in FRAME_DEV} & {normalized(task) for task in (*TRAIN, *DEV)}:
        raise ValueError("Held-out context panel repeats a prior task")
    all_training = [*train_rows, *candidate_rows(context_train)]
    expanded_labels = np.asarray([row[4] for row in all_training])
    context_rows = candidate_rows(context_dev)
    context_results = {}
    for name, training, target, blend in (
        ("local_with_context_training", all_training, expanded_labels, "local"),
        ("joint_with_context_training", all_training, expanded_labels, "joint"),
        ("local_and_joint_before_context_training", train_rows, labels, "both"),
        ("local_and_joint_with_context_training", all_training, expanded_labels, "both"),
    ):
        def features(rows):
            if blend == "both":
                return np.concatenate((vectors(rows, False), vectors(rows, True)), axis=1)
            return vectors(rows, blend == "joint")

        predict = fit_relevance_scores(features(training), target)
        focus_predictions = predict(features(context_rows)) >= 0
        original_predictions = predict(features(dev_rows)) >= 0
        context_results[name] = {**paired_focus(context_dev, context_rows, focus_predictions),
                                 "full_context_requests": score_panel(context_dev, context_rows, focus_predictions),
                                 "original_panel": score_panel(development, dev_rows, original_predictions)}
    report = {"scope": "synthetic exact task spans; candidate punctuation boundaries; offline only; no routing or production claims",
              "encoder_sha256": sha, "embedding_device": str(next(model.parameters()).device), "embedding_precision": "fp32",
              "fit_device": "cpu", "fit_precision": "fp64", "training_sha256": digest(train), "development_sha256": digest(development),
              "training_requests": len(train), "training_candidates": len(train_rows), "training_task_candidates": int(labels.sum()),
              "development_requests": len(development), "development_candidates": len(dev_rows), "abstention_margin": .15,
              "results": arm_results, "context_switch": {"training_sha256": digest(context_train),
                                                          "development_sha256": digest(context_dev), "results": context_results}}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
