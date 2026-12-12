"""Learn clause authority and replay rule sufficiency for known objects and versions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from laya.common import serialize_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, structural
from validate_crossed_evidence_relevance import digest
from validate_frozen_encoder import fit_readout
from validate_task_evidence_mask import fit_relevance_scores


# Order: authorized text, revoked quote, index entry, draft. Each cites a value.
TRAIN_FRAMES = (
    ("签发正文规定为{}，可照此办理。", "旧表原写{}，现已废止。", "目录对{}有索引，请另调原件。", "试拟{}，该项未签批。"),
    ("在用条文给出的值是{}。", "已失效的原登记值为{}。", "按{}检索附件，本页未收正文。", "评审单提议{}，仍待通过。"),
    ("正式执行单明确写{}。", "取消执行的稿曾用{}。", "查询词是{}，它指向尚未调阅的资料。", "收集意见时先填{}，还没有定案。"),
    ("签章件的实际要求是{}。", "撤下的版本中录有{}。", "附件地址关联词为{}，此处不是条款。", "内部讨论把{}作为推荐，未获批准。"),
    ("以核准通知上的{}为准。", "此前采用的{}已由签发方撤销。", "资料指针列{}，点击后才会看到规则。", "研拟阶段曾列{}，没有生效日。"),
    ("规程已核签，执行{}。", "被注销的工本曾规定{}。", "系统只显示用{}定位相应条文。", "草图建议{}，等审核再实施。"),
    ("本轮有效登记就是{}。", "作废签章曾写{}。", "归档号的索引短句显示{}，正文缺页。", "未发放的提案用的是{}。"),
    ("主管下发了正式值{}。", "停用通知中记载原值{}。", "借阅屏把{}标为检索标签。", "流程编辑器暂填{}以供讨论。"),
    ("审批已完结，批准值为{}。", "已取消的版本留有{}记录。", "定位用{}，实际内容需另提取。", "初审建议{}，结论仍空白。"),
    ("正文生效后明确采用{}。", "已收回文号的正文原为{}。", "检索行上有{}，答复需以未附原文为据。", "样表填了{}，等待主管决定。"),
    ("现行签批值为{}。", "过期制度旧值{}现不执行。", "正文所在页面见{}索引，材料未同时提交。", "起草人试填{}，此件未发。"),
    ("盖章通知要求用{}。", "撤销单提及旧值{}。", "附录仅以{}指向案卷。", "待定的拟定值为{}。"),
)
DEV_FRAMES = (
    ("办件章落在本条，按{}执行。", "已消号的副页写着{}，留作查验旧记录。", "{}出现在库内导览词中，原文仍在柜里。", "试排位置暂记{}，等待定稿人落款。"),
    ("主簿发放行确认后以{}办理。", "{}是收回单据的旧填写内容。", "想看原句须按{}去查馆藏正文。", "送签件尚未下发，铅笔栏写{}。"),
    ("发放台复核通过，可用{}。", "销签后{}只在历史页中残留。", "图册提供{}供定位，约束还在内页。", "初次会签讨论{}，签名尚未齐。"),
    ("审结的办件使用{}。", "改版时此前的{}条款已经终止。", "{}是文件搜索短语，签发页未附。", "备稿偏向{}，实件决定要后补。"),
    ("本批工作单最后落章值是{}。", "{}沿用了去年标准，那一版已停。", "本纸只给出路标{}，原文请从编号页取得。", "{}只是候选填法，审批人还未签。"),
    ("生效的经办要求写作{}。", "被撤销的例证中有{}。", "阅览器提示检索{}，全文未加载。", "会上记录建议{}，等待下一次审批。"),
    ("正式工单经放行后以{}为定。", "曾标{}的做法已经被收回。", "供调卷的关键词是{}，凭关键词无法知道条款全文。", "试用期内先用{}作批注，没有成为规定。"),
    ("现场下发件核定了{}。", "现在只能在封存页看到{}，原文已不适用。", "{}标的是索引入口，后面的原文另取。", "审阅员提出{}，处置单还没有落章。"),
)
DEV_PAIRED_FRAMES = (
    ("原签章的执行值为{}，", "本次复查维持该页。", "本次复查销掉该页。"),
    ("工票包内正式值写{}，", "这张夹在有效件中。", "这张只归入旧样册。"),
    ("历史两栏都抄有已核准的{}，", "本批沿用该栏。", "本批已移除此栏。"),
    ("盖章件曾规定{}，", "此次再签同一规定。", "此次回收这道规定。"),
    ("原执行命令定为{}，", "复核员确认沿用。", "复核员注明撤回。"),
    ("签发条上出现正式值{}，", "它在本期继续有效。", "它从本期开始退役。"),
    ("批准稿正文采用{}，", "末页勾选继续采用。", "末页勾选终止采用。"),
    ("发放签条列出的生效值为{}，", "今日登记在用。", "今日登记停用。"),
)
TRAIN_PAIRED_FRAMES = (
    ("先前签字指明{}，", "当前复核照常执行。", "当前复核停止执行。"),
    ("由新审批决定继续沿用时有效。", "该受审条目的原用值是{}，本轮决定沿用。", "该受审条目的原用值是{}，本轮决定作废。"),
    ("批办前次给定{}，", "这次批准继续应用。", "这次批准停止应用。"),
    ("前次审核确认{}，", "更新单保留这行。", "更新单删掉这行。"),
    ("流程旧件写{}，", "新发件照办同一行。", "新发件明确不再照办。"),
    ("已复核的原来值{}，", "改版编号下仍可采用。", "改版编号下已不可采用。"),
    ("本条最新决定已经落章。", "前件采用{}，新件确认不改。", "前件采用{}，新件确认撤销。"),
    ("办结单曾公布{}，", "新一批仍遵守。", "新一批停止遵守。"),
    ("历史说明的正式值是{}，", "复签仍采用旧定值。", "复签已清除旧定值。"),
    ("先前第一个签章值为{}，", "审核意见为继续执行。", "审核意见为终止执行。"),
    ("复验的判定由登记页给出。", "原登记为{}，当期留存该条并执行。", "原登记为{}，当期原样封存仅供回看。"),
    ("下发人核准过{}，", "本轮再次确认。", "本轮通知撤回。"),
)
HOLDOUT_PAIRED_FRAMES = (
    ("留底纸上已核准的是{}，", "现役册还保留同条。", "现役册已抽掉该条。"),
    ("新送来的封面要求按本期清单判断。", "前件批准值为{}，此页获准并入本期。", "前件批准值为{}，此页只准作校对抄件。"),
    ("上一轮签押使用{}，", "本班未更动该批准项。", "本班已经刮销该批准项。"),
    ("先前有正式执行值{}，", "换用新封套但值照原样。", "换用新封套且旧值不再沿用。"),
    ("本期勘验注记以签批栏为准。", "原签批给的是{}，复签栏表示保持。", "原签批给的是{}，复签栏表示剔除。"),
    ("会签原件核定{}，", "追加的页边章确认延续。", "追加的页边章表明退出。"),
    ("上一张生效单读作{}，", "受理端把本条并入执行本。", "受理端把本条移去历史本。"),
    ("更换归档页时同时核对条款。", "旧页登记{}，本次重盖章作为在用值。", "旧页登记{}，本次加盖封存章留作对比。"),
)
FIELDS = (
    (("封存时限", "两日内", "五日内"), ("移交凭单", "归件回执", "转交联")),
    (("冲洗时长", "六分钟", "九分钟"), ("标记形式", "蓝色圆点", "白色横纹")),
    (("装架层数", "最多两层", "单层"), ("看护间隔", "半小时", "一小时")),
    (("放行窗口", "上午九点到十点", "下午两点到三点"), ("复测次数", "两次", "三次")),
    (("防护等级", "低挡", "高挡"), ("回库凭证", "签收票", "返还底单")),
    (("停放界线", "黄线以内", "灰线以外"), ("预留垫片", "软边垫", "双环垫")),
    (("登记日期", "每月首个工作日", "每月末日"), ("签收联数", "一联", "两联")),
    (("退还次序", "先辅件后主件", "先主件后辅件"), ("入列记号", "银线标", "蓝底标")),
    (("复验间距", "三毫米", "五毫米"), ("拣配工具", "平嘴夹", "弧口钳")),
    (("松紧档位", "一档", "三档"), ("外箱标签", "琥珀窄条", "灰色圆贴")),
    (("成册尺寸", "十六开", "三十二开"), ("印章位置", "首页右上", "尾页下方")),
    (("挂置方位", "水平挂置", "朝下挂置"), ("核验时点", "换班前", "完成清场后")),
    (("归柜期限", "当日结束前", "两天内"), ("粉尘复核", "称重复核", "滤纸复核")),
    (("短驳频次", "每天一次", "每周三次"), ("装卸签条", "桔底签", "蓝纹签")),
    (("保养温度", "二十二摄氏度", "二十八摄氏度"), ("抽样比例", "百分之五", "百分之十")),
    (("交接路径", "东廊中转", "从南门接收"), ("接收戳记", "长方戳", "圆形戳")),
    (("配柜类别", "通风柜", "闭合柜"), ("封袋条码", "单联蓝码", "双联白码")),
    (("测距要求", "留出十厘米", "留出二十厘米"), ("入台静置", "十分钟", "五分钟")),
    (("整形参数", "厚度两毫米", "厚度三毫米"), ("对版标记", "右侧灰点", "左下黑圈")),
    (("临存上限", "八盒", "五盒"), ("导流片材", "硬纹薄片", "带槽橡片")),
)
QUOTED = re.compile(r"「([^」]+)」")
VARIANTS = ("complete", "field_one_index", "field_two_index", "both_index", "wrong_object",
            "wrong_revision", "revoked", "conflict", "same_value_twice", "draft")


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    task: str
    object_name: str
    revision: str
    fields: tuple[str, str]
    claims: tuple[tuple[str, bool], ...]
    gold: str


def panel(split, frames):
    offset = 0 if split == "train" else len(TRAIN_FRAMES)
    for index, wording in enumerate(frames, 1):
        ordinal = index + offset
        target, alternate = f"澄蓝工票{ordinal:02d}", f"北岸留样{ordinal:02d}"
        revision, old = f"当前卷{ordinal:02d}", f"归档卷{ordinal:02d}"
        attributes = FIELDS[ordinal - 1]
        fields = tuple(item[0] for item in attributes)
        task = f"请针对{target}的{revision}，确认「{fields[0]}」和「{fields[1]}」后整理为交接指引。"

        def claim(field, status, entity=target, ver=revision, second_value=False):
            value = attributes[field][1 + int(second_value)]
            text = f"{entity}在{ver}关于{fields[field]}的材料。{wording[status].format(f'「{value}」')}"
            return text, status == 0

        first, second = claim(0, 0), claim(1, 0)
        for variant, claims in zip(VARIANTS, (
            (first, second), (claim(0, 2), second), (first, claim(1, 2)), (claim(0, 2), claim(1, 2)),
            (first, claim(1, 0, entity=alternate)), (first, claim(1, 0, ver=old)),
            (first, claim(1, 1)), (first, second, claim(1, 0, second_value=True)), (first, second, second),
            (first, claim(1, 3)),
        ), strict=True):
            shuffled = list(claims)
            random.Random(digest((split, ordinal, variant))).shuffle(shuffled)
            yield Case(f"{split}-{ordinal:02d}", variant, task, target, revision, fields, tuple(shuffled),
                       "skip" if variant in ("complete", "same_value_twice") else "retrieve")
        if split == "development":
            prefix, retained, annulled = DEV_PAIRED_FRAMES[index - 1]
            value = attributes[1][1]
            text = f"{target}在{revision}关于{fields[1]}的材料。" + prefix.format(f"「{value}」")
            yield Case(f"{split}-{ordinal:02d}", "paired_retained", task, target, revision, fields,
                       (first, (text + retained, True)), "skip")
            yield Case(f"{split}-{ordinal:02d}", "paired_annulled", task, target, revision, fields,
                       (first, (text + annulled, False)), "retrieve")


def matches(case, text):
    if case.object_name not in text or case.revision not in text:
        return None
    fields = [field for field in case.fields if field in text]
    values = QUOTED.findall(text)
    return (fields[0], values[0]) if len(fields) == len(values) == 1 else None


def normalized_clause(text):
    return QUOTED.sub("〔条款值〕", text.partition("的材料。")[2])


def authority_labels(cases):
    labels = {}
    for case in cases:
        for text, valid in case.claims:
            clause = normalized_clause(text)
            if clause in labels and labels[clause] != valid:
                raise ValueError("Conflicting authority labels for the same wording")
            labels[clause] = valid
    return labels


def combined(cases, sources, whole, status, rule):
    if rule == "whole_text":
        return whole(cases, sources)
    actions = []
    for case, records in zip(cases, sources, strict=True):
        fields = defaultdict(set)
        for text, reference in records:
            match = matches(case, text)
            accepted = reference if rule == "reference_authority" else (
                rule == "any_matching_value" or status[normalized_clause(text)]
            )
            if match and accepted:
                field, value = match
                fields[field].add(value)
        if rule == "any_authority":
            sufficient = bool(fields)
        elif rule == "only_check_presence":
            sufficient = all(fields[field] for field in case.fields)
        else:
            sufficient = all(len(fields[field]) == 1 for field in case.fields)
        actions.append("skip" if sufficient else "retrieve")
    return actions


def metric_rows(cases, predictions):
    counts = defaultdict(Counter)
    for case, observed in zip(cases, predictions, strict=True):
        counts[case.variant].update(tasks=1, correct=observed == case.gold, incorrect_skip=observed == "skip" and case.gold != "skip")
    return dict(counts)


def paired(cases, predictions):
    pairs = defaultdict(dict)
    for case, observed in zip(cases, predictions, strict=True):
        if case.variant in ("paired_retained", "paired_annulled"):
            pairs[case.family][case.variant] = observed == case.gold
    if any(len(outcomes) != 2 for outcomes in pairs.values()):
        raise ValueError("Retained and annulled pair is incomplete")
    return {"pairs": len(pairs), "both_correct": sum(all(outcomes.values()) for outcomes in pairs.values())}


def held_out_pairs(cases):
    full = [case for case in cases if case.variant == "complete"]
    for case, (prefix, retained, annulled) in zip(full, HOLDOUT_PAIRED_FRAMES, strict=True):
        first, second = sorted(case.claims, key=lambda claim: case.fields.index(matches(case, claim[0])[0]))
        value, = QUOTED.findall(second[0])
        header = second[0].partition("的材料。")[0] + "的材料。"
        for variant, suffix, operative in (
            ("paired_retained", retained, True), ("paired_annulled", annulled, False),
        ):
            statement = header + (prefix + suffix).format(f"「{value}」")
            yield Case(case.family, variant, case.task, case.object_name, case.revision, case.fields,
                       (first, (statement, operative)), "skip" if operative else "retrieve")


def score_authority(labels, predictions):
    return {"positive": sum(labels.values()), "negative": len(labels) - sum(labels.values()),
            "positive_correct": sum(bool(predictions[text]) for text, value in labels.items() if value),
            "negative_correct": sum(not predictions[text] for text, value in labels.items() if not value)}


def group_cases(cases, tokenizer):
    by_family = defaultdict(list)
    for case in cases:
        by_family[case.family].append(case)
    results = {}
    families = sorted(by_family)
    maximum = 0
    for size in (2, 4, 8):
        results[size] = []
        for index in range(12):
            rng = random.Random(digest(("rule-composition", size, index)))
            members = [rng.choice(by_family[family]) for family in rng.sample(families, size)]
            sources = [record for case in members for record in case.claims]
            rng.shuffle(sources)
            texts = [case.task for case in members]
            final = request_text(texts, [])
            structural(tokenizer, final, texts)
            state = [{"role": "user", "content": "\n".join(text for text, _ in sources)}, {"role": "user", "content": final}]
            maximum = max(maximum, len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"]))
            results[size].append((members, sources))
    return results, maximum


def whole_features(encode, cases, sources):
    return encode([(case.task, "\n".join(text for text, _ in records))
                   for case, records in zip(cases, sources, strict=True)]).astype(np.float64)


def grouped_metrics(grouped, predict):
    results = {}
    for size, requests in grouped.items():
        totals = Counter()
        for members, sources in requests:
            observed = predict(members, sources)
            totals.update(requests=1, tasks=size, covered=bool(observed), full_correct=observed == [case.gold for case in members],
                          actions_correct=sum(case.gold == action for case, action in zip(members, observed)),
                          incorrect_skip=sum(action == "skip" and case.gold != "skip"
                                             for case, action in zip(members, observed)))
        results[size] = totals
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train, development = list(panel("train", TRAIN_FRAMES)), list(panel("development", DEV_FRAMES))
    train_labels, dev_labels = authority_labels(train), authority_labels(development)
    def normalized(rows):
        return {normalized_state([{"role": "user", "content": text}]) for text in rows}

    if normalized(train_labels) & normalized(dev_labels):
        raise ValueError("Authority clause wording overlaps partitions")
    if normalized(case.task for case in train) & normalized(case.task for case in development):
        raise ValueError("Task wording overlaps partitions")
    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    grouped, maximum = group_cases(development, segmentation)
    if maximum > 4096:
        raise ValueError("Structural context exceeded the long-request limit")
    started = perf_counter()
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    model_ms = (perf_counter() - started) * 1000
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    started = perf_counter()
    encode([("首次核对的合成输入。", None)])
    first_ms = (perf_counter() - started) * 1000
    features = encode([(text, None) for text in train_labels]).astype(np.float64)
    readout = fit_relevance_scores(features, np.asarray(list(train_labels.values())))
    started = perf_counter()
    filter_scores = readout(encode([(text, None) for text in dev_labels]).astype(np.float64))
    filter_ms = (perf_counter() - started) * 1000
    predicted_authority = dict(zip(dev_labels, filter_scores >= 0, strict=True))
    added_wording = {(prefix + suffix).format("〔条款值〕"): retained
                     for prefix, retained_text, annulled_text in TRAIN_PAIRED_FRAMES
                     for retained, suffix in ((True, retained_text), (False, annulled_text))}
    holdout = list(held_out_pairs(development))
    holdout_labels = authority_labels(holdout)
    new_holdout_wording = [normalized_clause(item.claims[1][0]) for item in holdout]
    if (normalized(added_wording) & normalized(train_labels | dev_labels | holdout_labels)
            or normalized(train_labels | dev_labels) & normalized(new_holdout_wording)):
        raise ValueError("Additional authority training overlaps an evaluation wording")
    expanded_train = train_labels | added_wording
    improved = fit_relevance_scores(encode([(text, None) for text in expanded_train]).astype(np.float64),
                                    np.asarray(list(expanded_train.values())))
    holdout_grouped, holdout_max = group_cases(holdout, segmentation)
    if holdout_max > 4096:
        raise ValueError("Holdout grouping exceeded the structural context limit")

    def predict_authority(model, labels):
        predictions = model(encode([(text, None) for text in labels]).astype(np.float64)) >= 0
        return dict(zip(labels, predictions, strict=True))

    augmentation = {"training_added_clauses": len(added_wording), "training_added_sha256": digest(added_wording),
                    "holdout_requests": len(holdout), "holdout_sha256": digest([asdict(case) for case in holdout]),
                    "holdout_grouped_max_tokens": holdout_max, "results": {}}
    for name, coefficients in (("original", readout), ("expanded", improved)):
        augmentation["results"][name] = {}
        for split, inputs, labels, requests in (("initial_development", development, dev_labels, grouped),
                                                 ("holdout_pairs", holdout, holdout_labels, holdout_grouped)):
            predicted = predict_authority(coefficients, labels)
            outcomes = combined(inputs, [case.claims for case in inputs], None, predicted, "all_fields_and_consistency")
            augmentation["results"][name][split] = {
                "authority": score_authority(labels, predicted), "actions": metric_rows(inputs, outcomes),
                "same_value_scope_pairs": paired(inputs, outcomes),
                "grouped": grouped_metrics(requests, lambda members, sources: combined(
                    members, [sources] * len(members), None, predicted, "all_fields_and_consistency")),
            }
    action_labels = ("retrieve", "skip")
    pooled = fit_readout(whole_features(encode, train, [case.claims for case in train]),
                         [{"request_id": str(index), "label": case.gold} for index, case in enumerate(train)],
                         labels=action_labels)

    def full_text_predict(cases, sources):
        return [action_labels[i] for i in pooled(whole_features(encode, cases, sources)).argmax(axis=1)]

    methods = ("whole_text", "any_matching_value", "any_authority", "only_check_presence",
               "all_fields_and_consistency", "reference_authority")
    results = {}
    for method in methods:
        predictions = combined(development, [case.claims for case in development], full_text_predict, predicted_authority, method)
        if method == "reference_authority" and predictions != [case.gold for case in development]:
            raise ValueError("Reference clauses did not recover actions")
        def predict_group(members, sources):
            # The whole-text control rejects the entire request when any input would truncate.
            if method == "whole_text":
                evidence = "\n".join(text for text, _ in sources)
                if any(len(tokenizer(case.task, text_pair=evidence, truncation=False)["input_ids"]) > limit for case in members):
                    return []
            observed = combined(members, [sources] * len(members), full_text_predict, predicted_authority, method)
            if method == "reference_authority" and observed != [case.gold for case in members]:
                raise ValueError("Reference authority crossed task scope during regrouping")
            return observed

        results[method] = {"single_by_variant": metric_rows(development, predictions),
                           "same_value_scope_pairs": paired(development, predictions),
                           "grouped": grouped_metrics(grouped, predict_group)}
    report = {
        "scope": "synthetic evidence composition; given object, version, requested fields and passage boundaries; no policy deployment",
        "encoder_sha256": sha, "device": str(next(model.parameters()).device), "encoder_precision": "fp32",
        "fit_device": "cpu", "fit_precision": "fp64", "train_sha256": digest([asdict(case) for case in train]),
        "dev_sha256": digest([asdict(case) for case in development]), "train_requests": len(train),
        "dev_requests": len(development), "train_authority_wordings": len(train_labels),
        "dev_authority_wordings": score_authority(dev_labels, predicted_authority),
        "grouped_max_tokens": maximum,
        "timing": {"cold_encoder_load_ms": round(model_ms, 2), "cold_first_encode_ms": round(first_ms, 2),
                   "warm_batch_authority_encode_and_score_ms": round(filter_ms, 2),
                   "warm_batch_unique_clauses": len(dev_labels)},
        "results": results, "authority_augmentation": augmentation,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
