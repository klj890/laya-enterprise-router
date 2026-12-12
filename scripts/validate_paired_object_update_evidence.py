"""Compare pooled and paired evidence supervision for synthetic conversation updates."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_context_pair_training import PAIR_WEIGHT
from validate_conversation_object_updates import FAMILIES, KINDS, TRAIN, cases, classify, grouped_requests, metrics
from validate_crossed_evidence_relevance import digest
from validate_frozen_encoder import fit_readout


OBJECT = "〔对象〕"
TRAIN_CONTRASTS = (
    ("派出单写的是{}。", "我确认这次安排。{}", "前单作废，这次按修订版执行。{}",
     "我撤回下面这个已签安排。{}", "下面这句摘自去年的台账。{}"),
    ("当班由{}接手。", "{}这条安排已经批准。", "{}请用这一条顶替前一决定。",
     "{}这项任命现已撤销。", "{}这句只是假定情形。"),
    ("当前表里勾选了{}。", "现场确认如下。{}", "我勾错了上一行，重新填。{}",
     "请撤销这一行的确认。{}", "在培训截图里看到这样的行。{}"),
    ("交割窗口是{}。", "这条登记现已签章生效。{}", "上一条才是笔误，以这条覆盖。{}",
     "这条登记的签章已被注销。{}", "上期曾这样登记。{}"),
    ("最后入库的是{}。", "{}这就是已经核对的实单。", "{}改用这条，我刚才把对象报反了。",
     "{}请删掉这一项的已确认记录。", "{}这一行从演示数据抄来。"),
    ("发运核准项为{}。", "我接受本次核准结果。{}", "签发对象登记错误，以下取代上报。{}",
     "此记录已退回，核准不再成立。{}", "这是范例说明所附图片上的文字。{}"),
    ("交班登记为{}。", "现按签完的登记办理。{}", "原记录写错，以下为新签发内容。{}",
     "收回我对以下记录的认可。{}", "我引用下面旧班的抄本给你看。{}"),
    ("本期上传对象是{}。", "{}这是提交前复核签署的结果。", "{}这条启用并顶掉刚才那一条。",
     "{}这条许可已由具体负责人取消。", "{}草拟时用这行占位，尚未批准。"),
    ("委托对象已经写为{}。", "{}现认可这项填报。", "{}这是对前一填报的勘误。",
     "{}此前的认可现在收回。", "{}如果走这样的委托，还须另外申请。"),
    ("复测单选用了{}。", "我同意本单上的最终选择。{}", "把原来那张划掉，用下面的新单。{}",
     "这一对象的签批不再有效。{}", "下面只转述预案，是否采用另议。{}"),
    ("这次轮换采用{}。", "{}业务主管已确认。", "{}把本条作为对原选择的替换。",
     "{}取消批准这条安排，其余照旧。", "{}这是上次轮换安排的备份。"),
    ("验收入册的是{}。", "我实际验的是下面这个对象。{}", "刚发的对象串号，要用这条新结果。{}",
     "对下面这条验收我不再确认。{}", "以下来自不再执行的样稿。{}"),
)

FRESH_CONTRASTS = (
    ("sashes", "查这套窗扇装配时要留多大缝。", ("内推扇", "外折扇"), "配件章落在{}栏。",
     "作为本单的核定项，我认可这条。{}", "上一笔认错栏了，把旧签字抹去后按这条重记。{}",
     "已经签过的这一栏现被划销。{}", "这只是历年出样册的摘记。{}"),
    ("meters", "核对本件校表是否还要附零点记录。", ("回转计", "直线计"), "复查结论登记为{}。",
     "{}这是本件的最终核验结论。", "{}新抄出的这一笔接替原先落错的位置。",
     "{}这笔核验已从正式簿内除名。", "{}请把此行仅看作去年的留底。"),
    ("wardrobes", "按适用办法查这批衣柜交付的清单。", ("樟纹柜", "柚格柜"), "交货单钩选的是{}。",
     "签收人刚对这一行落章。{}", "取消刚才报错的柜型，重新以眼前这行登记。{}",
     "单据勾选虽保留，审批已退回并撤销该项。{}", "枚举校对实例时借用了下面的写法。{}"),
    ("crates", "说明这个周转箱消毒后应放到哪个区。", ("蓝盖筐", "灰沿筐"), "处理单核定{}。",
     "本批经办人给出的正式结论是以下这句。{}", "刚说的对象记串了，其效力取消。正确单子是这句。{}",
     "以下对象已从本批办理范围内剔出。{}", "以下文字取自上一张样板表，目前没有采用。{}"),
    ("lanterns", "按现行说明查灯罩出厂所用的包装。", ("纸棱罩", "布弧罩"), "放行条目是{}。",
     "{}这行在放行台刚验过章。", "{}请清掉上一笔放行项，这行才是本次的项目。",
     "{}此前盖在这行的许可戳已失效。", "{}这是旧培训卷里的模拟放行文字。"),
    ("winding", "核对线盘搬运的现行托架要求。", ("合叶盘", "圆肩盘"), "调拨条上写的是{}。",
     "把这句作为本次所处理的型号。{}", "之前的型号被传错了，正确项按这里。{}",
     "请去掉这句里那个型号的已确认状态。{}", "如果改走备用流程，或许会填这句。{}"),
    ("vests", "核对这款背心作业前应加哪种反光标。", ("扣绳衣", "束腰衣"), "填写的布样是{}。",
     "我签过这条确认，照此处理。{}", "签过的型号不对，以这句替掉旧选择。{}",
     "这个已签布样不再采用，请销账。{}", "原材料样单附着此句，供核对写法用。{}"),
    ("cork", "确认本批瓶塞回收所需的交接凭据。", ("薄箍塞", "实芯塞"), "归档指向{}。",
     "{}本批的签批结果有效。", "{}这一行更替此前误签的对象，原决定到此失效。",
     "{}请查销这一行的盖章确认。", "{}这只是在假设交接时举的例子。"),
)
FRESH = tuple((family, task, options, *(frame.format(statement) for frame in frames))
              for family, task, options, statement, *frames in FRESH_CONTRASTS)


def training():
    base = [(template.format(OBJECT), kind) for kind, templates in TRAIN.items() for template in templates]
    paired = [(frame.format(statement.format(OBJECT)), kind) for statement, *frames in TRAIN_CONTRASTS
              for kind, frame in zip(KINDS, frames, strict=True)]
    return base, paired


def comparison_pairs(base_count, groups, matched):
    pairs = []
    for left, right in combinations(range(len(KINDS)), 2):
        for group in range(groups):
            other = group if matched else (group + right - left) % groups
            pairs.append((base_count + group * len(KINDS) + left,
                          base_count + other * len(KINDS) + right))
    return pairs


def anonymized(families):
    return [[text.format(OBJECT) for text in wording] for _, _, _, *wording in families]


def audit_text(base, paired):
    def normalize(texts):
        return {normalized_state([{"role": "user", "content": text}]) for text in texts}

    partitions = [
        [text for text, _ in [*base, *paired]],
        [text for group in anonymized(FAMILIES) for text in group],
        [text for group in anonymized(FRESH) for text in group],
    ]
    sets = [normalize(texts) for texts in partitions]
    if any(len(texts) != len(words) for texts, words in zip(partitions, sets, strict=True)):
        raise ValueError("Duplicated evidence wording in a partition")
    if any(first & second for first, second in combinations(sets, 2)):
        raise ValueError("Training and development overlap in anonymized evidence wording")
    for (_, _, _, statement, *_), texts in zip(FRESH_CONTRASTS, anonymized(FRESH), strict=True):
        if not all(statement.format(OBJECT) in text for text in texts):
            raise ValueError("The shared statement differs within a fresh family")
    for column in (0, 1):
        if {row[column] for row in FRESH} & {row[column] for row in FAMILIES}:
            raise ValueError("Development family or task overlaps the legacy panel")


def event_inputs(families):
    return {text.format(option): text.format(OBJECT) for _, _, options, *wording in families
            for option in options for text in wording}


def evidence_metrics(families, predict):
    groups = anonymized(families)
    confusion = {kind: dict.fromkeys(KINDS, 0) for kind in KINDS}
    correct = Counter()
    for texts in groups:
        outcomes = [predict(text) for text in texts]
        for expected, observed in zip(KINDS, outcomes, strict=True):
            confusion[expected][observed] += 1
        correct.update(all_variants=outcomes == list(KINDS),
                       confirm_and_replace=outcomes[:2] == list(KINDS[:2]),
                       replace_and_inert=[outcomes[1], outcomes[3]] == [KINDS[1], KINDS[3]])
    return {"wording_families": len(groups), "correct_pairs": correct, "confusion": confusion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    base, paired = training()
    audit_text(base, paired)
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    old_predictions, old_train_hash = classify(event_inputs(FAMILIES) | event_inputs(FRESH), encode)
    rows = [{"request_id": str(index), "label": kind} for index, (_, kind) in enumerate([*base, *paired])]
    features = encode([(text, None) for text, _ in [*base, *paired]]).astype(np.float64)
    readouts = {
        "base_multiclass": fit_readout(features[:len(base)], rows[:len(base)], labels=KINDS),
        "augmented_pooled": fit_readout(features, rows, labels=KINDS),
    }
    groups = len(TRAIN_CONTRASTS)
    for name, matched in (("augmented_matched_pairs", True), ("augmented_mismatched_pairs", False)):
        pairs = comparison_pairs(len(base), groups, matched)
        readouts[name] = fit_readout(features, rows, pairs=pairs, pair_weight=PAIR_WEIGHT, labels=KINDS)

    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)

    def reference(event):
        return event.kind

    report = {
        "scope": "author-generated synthetic development; supplied names and rule availability; no serving changes",
        "encoder_sha256": sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
        "fit_device": "cpu", "fit_precision": "fp64",
        "base_training": {"wording": len(base), "sha256": old_train_hash},
        "added_training": {"wording": len(paired), "groups": groups, "sha256": digest(paired),
                           "contrasts_per_arm": groups * 6, "contrast_weight": PAIR_WEIGHT},
        "evaluation": {},
    }
    for split, families in (("legacy", FAMILIES), ("fresh", FRESH)):
        inputs = event_inputs(families)
        texts = tuple(dict.fromkeys(inputs.values()))
        vectors = encode([(text, None) for text in texts]).astype(np.float64)
        old = {text: old_predictions[raw] for raw, text in inputs.items()}
        methods = {"previous_one_vs_rest": old}
        methods.update({name: dict(zip(texts, [KINDS[index] for index in readout(vectors).argmax(axis=1)], strict=True))
                        for name, readout in readouts.items()})
        development = list(cases(families))
        grouped, maximum = grouped_requests(development, segmentation, reference)
        if maximum > 4096:
            raise ValueError("Grouped conversation exceeds the context contract")
        single = {f"single-{index}": (case,) for index, case in enumerate(development)}
        panels = {"single": single}
        for size in (2, 4, 8):
            panels[f"grouped_{size}"] = {key: members for key, members in grouped.items() if len(members) == size}
        results = {}
        for name, predictions in methods.items():
            def classify_event(event):
                return predictions[inputs[event.text]]

            results[name] = {
                "evidence": evidence_metrics(families, predictions.__getitem__),
                "actions": {panel: metrics(requests, classify_event, "chronological", True, include_slices=panel == "single")
                            for panel, requests in panels.items()},
            }
        oracle = {panel: metrics(requests, reference, "chronological", True, include_slices=False)
                  for panel, requests in panels.items()}
        if any(result["correct_requests"] != result["requests"]
               or result["totals"]["binding_correct"] != result["totals"]["tasks"] for result in oracle.values()):
            raise ValueError("Reference evidence failed the chronological replay")
        report["evaluation"][split] = {
            "families_sha256": digest(families), "max_grouped_conversation_tokens": maximum, "results": results,
            "panel_sha256": {name: digest({key: [asdict(case) for case in members] for key, members in requests.items()})
                             for name, requests in panels.items()},
            "reference_evidence_actions": oracle,
        }
        if split == "fresh":
            pooled = methods["augmented_pooled"]

            def partial_reference(event, corrected_kind):
                return event.kind if event.kind == corrected_kind else pooled[inputs[event.text]]

            report["evaluation"][split]["partial_reference_after_pooled"] = {
                kind: {panel: metrics(requests, lambda event: partial_reference(event, kind),
                                      "chronological", True, include_slices=False)
                       for panel, requests in panels.items()}
                for kind in KINDS
            }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
