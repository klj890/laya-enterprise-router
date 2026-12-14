"""Evaluate evidence relevance while balancing the task and passage marginals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from context_relation_training import TRAIN_FAMILIES, training_requests
from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS
from independent_long_development import FAMILIES, project_all
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_frozen_encoder import RIDGE_PENALTY
from validate_task_evidence_mask import fit_relevance_scores


# Two tasks, one passage needed by both, one passage specific to each, and
# a passage about the same work item that is outside both requested scopes.
MULTI_PASSAGE = (
    ("lamp", "technical", "按当前图纸列出灯箱接地线截面。", "按当前图纸列出灯箱防水圈型号。",
     "灯箱测试记录同时收录 A 版和 B 版，发布单确认现用 B 版。",
     "灯箱图纸中 A 版接地线截面是 2.5 平方毫米，B 版是 4 平方毫米。",
     "灯箱图纸中 A 版用 R12 防水圈，B 版改用 R14 防水圈。",
     "灯箱前盖照片里的表面涂色在 A 版是灰色，B 版是浅蓝。"),
    ("cables", "technical", "查风机现用线束的应急替换件编号。", "确认风机现用线束固定扣间距。",
     "风机工作单两类线束图都附上，现场条码扫描结果是柔性线束。",
     "刚性线束的替换件是 P31，柔性线束的替换件是 P32。",
     "固定扣说明为刚性线束每 20 厘米一扣，柔性每 15 厘米一扣。",
     "风机线束库存记录的刚性线束和柔性线束都存放在北库。"),
    ("barriers", "operations", "给出西场本次护栏巡查开始时间。", "指出西场本次护栏巡查的交接柜号码。",
     "西场护栏巡查当日有日间和夜间两套安排，本次派工仅开夜间单。",
     "护栏巡查日间 09:00 开始，夜间 22:00 开始。",
     "护栏巡查日间到交接柜 3 交回记录，夜间改到交接柜 8。",
     "护栏巡查日间与夜间都可从西场南门旁的饮水点接水。"),
    ("pallets", "operations", "按现行作业单确认空托盘清点频率。", "按现行作业单确认空托盘破损应通知谁。",
     "空托盘现在走露天转运，旧的室内转运作业单仍夹在本期资料里。",
     "室内转运时每日清点一次，露天转运时每班次清点一次。",
     "室内空托盘破损通知仓储联络岗，露天破损通知转运班长。",
     "室内和露天空托盘的标签都用同一台打印机打印。"),
    ("coupon", "business", "按客户适用的券种说明补寄需要几天。", "按客户适用的券种说明由哪一方承担邮费。",
     "券订单已核实为纸质体验券，两种券的补寄条款均附。",
     "纸质体验券应在三天内补寄，月票券应在七天内补寄。",
     "体验券补寄邮费由销售点付，月票券补寄邮费由持券人付。",
     "体验券和月票券的原件存档都使用同一目录。"),
    ("wholesale", "business", "查眼前报价单要以什么货币出具。", "查眼前报价单几天后失效。",
     "报价台账列出外销和内销，本单的渠道审核锁定为外销。",
     "外销报价用美元，内销报价用人民币。",
     "外销报价有效五天，内销报价有效十天。",
     "外销和内销报价单的公司图标均用深蓝色。"),
    ("passes", "general", "确定访客证领用点的柜台号。", "确定这批访客证的归还时限。",
     "访客证单据区分听课人员和活动协助人员，名单是活动协助人员。",
     "听课访客证在 2 号柜台领取，活动协助访客证在 6 号柜台领取。",
     "听课访客应在当天归还证件，活动协助访客可在次日上午归还。",
     "听课和活动协助两类访客证都采用纵向版式。"),
    ("rooms", "general", "依照场务分配说明这次桌椅归位标准。", "依照场务分配说明这次茶具检查人。",
     "场务确认本次使用报告厅，培训室的方案也附在本期共享包。",
     "报告厅桌椅归位需按编号对齐，培训室归位按桌面颜色分区。",
     "报告厅茶具由服务主管检查，培训室茶具由楼层值班员检查。",
     "报告厅与培训室的背景音乐都从同一终端播放。"),
)


def crossed(families):
    by_domain = defaultdict(list)
    for family in families:
        by_domain[family[1]].append(family)
    groups = []
    for domain_families in by_domain.values():
        shifted = domain_families[1:] + domain_families[:1]
        for (family, domain, task, *own), (other, _, _, *foreign) in zip(domain_families, shifted, strict=True):
            for action, relevant, distractor in zip(LABELS, own, foreign, strict=True):
                groups.append((family, domain, other, action, task, relevant, distractor))
    if any(family == other or relevant == distractor for family, _, other, _, _, relevant, distractor in groups):
        raise ValueError("Crossing requires different same-domain families and passages")
    if Counter(row[-2] for row in groups) != Counter(row[-1] for row in groups):
        raise ValueError("Passages must appear equally often with either label")
    return groups


def normalized(text):
    return normalized_state([{"role": "user", "content": text}])


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def pairs(groups):
    return [(task, context) for *_, task, related, unrelated in groups for context in (related, unrelated)]


def multipassage_pairs():
    # Scores are presented in fixed order only for bookkeeping. Each model
    # receives the task and one passage at a time and cannot read this order.
    return [(task, block) for _, _, first, second, *blocks in MULTI_PASSAGE
            for task in (first, second) for block in blocks]


def pair_metrics(scores, *, threshold=None):
    paired = np.asarray(scores).reshape(-1, 2)
    summary = {"pairs": len(paired), "ranks_relevant_first": int((paired[:, 0] > paired[:, 1]).sum()),
               "ties": int((paired[:, 0] == paired[:, 1]).sum())}
    if threshold is not None:
        keep = paired >= threshold
        summary.update(relevant_kept=int(keep[:, 0].sum()), irrelevant_dropped=int((~keep[:, 1]).sum()),
                       both_correct=int((keep[:, 0] & ~keep[:, 1]).sum()))
    return summary


def multi_metrics(scores, *, threshold=None):
    scores = np.asarray(scores).reshape(-1, 2, 4)
    relevant = np.broadcast_to([[True, True, False, False], [True, False, True, False]], scores.shape)
    ranking_correct = (np.where(relevant, scores, np.inf).min(axis=-1)
                       > np.where(~relevant, scores, -np.inf).max(axis=-1))
    result = {"requests": len(scores), "tasks": int(ranking_correct.size),
              "both_required_rank_above_distractors": int(ranking_correct.sum()),
              "complete_request_ranking": int(ranking_correct.all(axis=-1).sum())}
    if threshold is not None:
        keep = scores >= threshold
        correct = (keep == relevant).all(axis=-1)
        result.update(shared_passage_kept=int(keep[:, :, 0].sum()), same_item_distractor_dropped=int((~keep[:, :, 3]).sum()),
                      exact_task_sets=int(correct.sum()), exact_request_sets=int(correct.all(axis=-1).sum()),
                      relevant_kept=int((keep & relevant).sum()), irrelevant_dropped=int((~keep & ~relevant).sum()))
    return result


def literal_overlap(task, passage):
    def bigrams(value):
        value = "".join(re.findall(r"\w", value.casefold()))
        return set(zip(value, value[1:]))

    first, second = bigrams(task), bigrams(passage)
    return len(first & second) / max(1, len(first | second))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train_groups, dev_groups = crossed(TRAIN_FAMILIES), crossed(FAMILIES)
    train, dev, multi = pairs(train_groups), pairs(dev_groups), multipassage_pairs()
    source_actions = np.asarray([row[3] for row in dev_groups])
    for column in (0, 1):
        train_text, dev_text, multi_text = ({normalized(row[column]) for row in partition}
                                            for partition in (train, dev, multi))
        if train_text & (dev_text | multi_text) or dev_text & multi_text:
            raise ValueError("Normalized text overlaps train and development partitions")
    if {row[0] for row in train_groups} & ({row[0] for row in dev_groups} | {row[0] for row in MULTI_PASSAGE}):
        raise ValueError("Scenario families overlap train and development")
    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    old = project_all(training_requests(), segmentation)
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    labels = np.tile([True, False], len(train_groups))
    old_score = fit_relevance_scores(interaction_features([task_and_evidence(row) for row in old], encode),
                                     np.asarray([row["is_focus"] for row in old], dtype=bool))
    train_interactions, dev_interactions, multi_interactions = (interaction_features(part, encode)
                                                                 for part in (train, dev, multi))
    interaction_score = fit_relevance_scores(train_interactions, labels)
    joint_score = fit_relevance_scores(encode(train), labels)
    task_only = fit_relevance_scores(encode([(task, None) for task, _ in train]), labels)
    evidence_only = fit_relevance_scores(encode([(evidence, None) for _, evidence in train]), labels)

    def cosine(part):
        return (encode([(task, None) for task, _ in part]) * encode([(evidence, None) for _, evidence in part])).sum(axis=1)

    scores = {
        "prior_filter": (old_score(dev_interactions), old_score(multi_interactions), 0.0),
        "crossed_interaction": (interaction_score(dev_interactions), interaction_score(multi_interactions), 0.0),
        "crossed_joint": (joint_score(encode(dev)), joint_score(encode(multi)), 0.0),
        "task_only": (task_only(encode([(t, None) for t, _ in dev])), task_only(encode([(t, None) for t, _ in multi])), 0.0),
        "passage_only": (evidence_only(encode([(e, None) for _, e in dev])),
                         evidence_only(encode([(e, None) for _, e in multi])), 0.0),
        "embedding_cosine_ranking": (cosine(dev), cosine(multi), None),
        "literal_bigram_ranking": ([literal_overlap(*row) for row in dev], [literal_overlap(*row) for row in multi], None),
    }
    results = {}
    for name, (dev_scores, multi_scores, threshold) in scores.items():
        paired_scores = np.asarray(dev_scores).reshape(-1, 2)
        results[name] = {"crossed": pair_metrics(paired_scores, threshold=threshold),
                         "by_source_action": {action: pair_metrics(paired_scores[source_actions == action], threshold=threshold)
                                              for action in LABELS},
                         "multipassage": multi_metrics(multi_scores, threshold=threshold)}
    task_control = results["task_only"]["crossed"]
    passage_control = results["passage_only"]["crossed"]
    if (task_control["ties"] != len(dev_groups) or task_control["both_correct"]
            or passage_control["relevant_kept"] + passage_control["irrelevant_dropped"] != len(dev_groups)):
        raise ValueError("A marginal-only control saw the other side of the pair")
    report = {"scope": "authored synthetic relevance development; supplied passage boundaries; no action or blind evaluation",
              "crossed_training": {"sha256": digest(train_groups), "pairs": len(train_groups),
                                   "families": len({row[0] for row in train_groups})},
              "crossed_development": {"sha256": digest(dev_groups), "pairs": len(dev_groups),
                                      "families": len({row[0] for row in dev_groups}),
                                      "pairs_by_source_action": Counter(row[3] for row in dev_groups)},
              "multipassage_development": {"sha256": digest(MULTI_PASSAGE), "requests": len(MULTI_PASSAGE),
                                           "task_passage_rows": len(multi)},
              "prior_training_rows": len(old), "prior_training_sha256": digest(old), "model_sha256": sha,
              "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "fit_device": "cpu", "fit_precision": "fp64", "ridge_penalty": RIDGE_PENALTY,
              "decision_threshold": 0.0, "results": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
