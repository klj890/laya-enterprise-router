"""Evaluate non-overlapping task span decoding with optional comma boundaries."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

from enterprise_router.candidate_data import normalized_state
from enterprise_router.public_screen_runner import digest
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_semantic_task_boundaries import (
    DEV, LEADING, TRAIN, document, masked_source, sealed, sentence_panel, sentence_spans, stress_panel,
)
from validate_task_evidence_mask import fit_relevance_scores


TRAIN_PAIRS = (
    ("请统计包装袋编号的重复次数", "顺便取得眼下出库架的告警值", "仅核对标成绿字的部分"),
    ("从修订单整理出库位变动", "另查单位值班手册要求几人登记", "以本次贴出的单据为来源"),
    ("按给出的长度换算距离", "请把说明标题改成正式邮件用语", "结果只保留两位小数"),
    ("请从仓内面板读取现存带锁料盒数量", "再算这里两组签发数的差", "只核验左侧的现场记录"),
    ("读取本次审查页的状态数", "另请查组织内部的验收发文要求", "忽略标有测试字样的记录"),
    ("请将归档短语译成德语", "另外汇总这里提到的未结金额", "保留括号里的工序记号"),
    ("指出办公室巡检单上未签名的姓名", "查询现有知识库中的月末巡检规定", "用纸质抄录件的栏位顺序"),
    ("把给出的问答改为通知的写法", "请从运输看板获取现时承运号", "不要改变人名和表头"),
    ("这里三段行程帮我合计分钟数", "再查内网车种适用的续费标准", "维持原来的计时单位"),
    ("核对附件中生效公告的发布时间", "同时读取当班屏幕的信号强度", "只处理右侧带圈的公告"),
    ("请整理交接单已给的三条去向", "然后按本机构规则确认应留存几个月", "按附件原有顺序列出"),
    ("帮我给这几行工作摘要加一个标题", "再核对最新待传单的总数", "标题只用已经写出的词"),
)

DEV_PAIRS = (
    ("把这段贴箱提醒改成一句白话", "请核对协会的报名退费规定", "至少保留原文里的车间名称"),
    ("从来客板读出现在还没签到的人数", "再查询新合同依据公司的保留期限", "只看右边的当日名单"),
    ("给眼前这些付款条目算出总额", "将附页的蒲团批次说明改写短一点", "只含右侧粉色笔圈出的条目"),
    ("请把抄下来的工段编号排序", "还得查本单位的门牌换领准则", "编号按字面次序比较"),
    ("从校样日志选出已经补印的版本", "另请读取班组面板的当前队列号", "留意边栏的附记仅用作对照"),
    ("列出维护附表中有备用线缆的架位", "顺带查组织内部回收的交接规定", "保持附件上的架位名称"),
    ("用现在给定的倍率重新换算产量", "请把说明短句翻译成俄语", "换算按记录纸上的小数位保留"),
    ("把取货提示中的冗余语气词删掉", "同时查本公司装卸开票的适用条款", "原有地址、时间和车号都保留"),
)

COMMA = re.compile(r"[,，、]")
MAX_ATOMS = 4
STRUCTURED_EPOCHS = 12
STRUCTURED_STEP = .1


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    text: str
    context: str
    parts: int
    before: int
    after: int

    @property
    def span(self):
        return self.start, self.end


def comma_panel(pairs, prefix, *, training):
    unresolved_prefix = ("前半句是一项当前工作，后半句只是历史资料。" if training else
                         "逗号后的那条取自废止工单，只留前半句待处理。")
    active_prefix = ("接下来的两件事都是本次工作。" if training else "后面并列的两条都在今天的办理范围内。")
    for index, (left, right, constraint) in enumerate(pairs):
        family = f"{prefix}-{index}"
        for kind, parts in (
            ("two_tasks", [(active_prefix, False), (left, True), ("，", False), (sealed(right), True)]),
            ("one_with_constraint", [(sealed(f"{left}，{constraint}"), True)]),
            ("trailing_old_instruction", [(unresolved_prefix, False), (left, True), ("，", False), (sealed(right), False)]),
        ):
            yield document(f"{family}:{kind}", family, kind, parts)


def trim(content, start, stop):
    raw = content[start:stop]
    return (start + len(raw) - len(raw.lstrip()), start + len(raw.rstrip())) if raw.strip() else None


def comma_candidates(content):
    masked = masked_source(content)
    coarse = sentence_spans(content) if masked is not None else None
    if coarse is None:
        return None
    candidates = []
    for sentence_index, (start, stop) in enumerate(coarse):
        cuts = list(COMMA.finditer(masked, start, stop))
        starts = [start, *(cut.end() for cut in cuts)]
        ends = [*(cut.start() for cut in cuts), stop]
        atoms = [trim(content, left, right) for left, right in zip(starts, ends, strict=True)]
        if len(atoms) > MAX_ATOMS or any(atom is None for atom in atoms):
            return None
        neighbor = ""
        if sentence_index:
            outside_start, outside_stop = coarse[sentence_index - 1]
            neighbor = content[outside_start:outside_stop]
        for first in range(len(atoms)):
            for last in range(first, len(atoms)):
                left, right = atoms[first][0], atoms[last][1]
                context = "\n".join(part for part in (neighbor, content[start:left], content[right:stop]) if part)
                candidates.append(Candidate(left, right, content[left:right], context, last - first + 1,
                                            first, len(atoms) - last - 1))
    return candidates


def non_overlapping(candidates, scores):
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda item: (item[0].end, item[0].start))
    ends = [candidate.end for candidate, _ in ranked]
    best = [(0.0, ())]
    for index, (candidate, score) in enumerate(ranked):
        skip = best[-1]
        compatible = bisect_right(ends, candidate.start, 0, index)
        previous_score, previous_spans = best[compatible]
        take = previous_score + score, (*previous_spans, candidate.span)
        best.append(take if score > 0 and (take[0], -len(take[1])) > (skip[0], -len(skip[1])) else skip)
    return set(best[-1][1])


def candidate_rows(cases):
    return {case["id"]: comma_candidates(case["content"]) for case in cases}


def structured_scores(cases, panels, vectorize, baseline):
    examples = []
    for row in cases:
        candidates = panels[row["id"]]
        features = vectorize(candidates)
        features = np.column_stack((features, np.ones(len(candidates))))
        reference = set(row["gold"])
        labels = np.asarray([candidate.span in reference for candidate in candidates])
        examples.append((candidates, features, baseline(features[:, :-1]), labels))
    weight = np.zeros(examples[0][1].shape[1])
    accumulated = np.zeros_like(weight)
    order = list(range(len(examples)))
    rng = random.Random(73)
    updates = 0
    for _ in range(STRUCTURED_EPOCHS):
        rng.shuffle(order)
        for index in order:
            candidates, features, start_score, reference = examples[index]
            chosen = non_overlapping(candidates, start_score + features @ weight)
            predicted = np.asarray([item.span in chosen for item in candidates])
            if not np.array_equal(reference, predicted):
                weight += STRUCTURED_STEP * (features[reference].sum(axis=0) - features[predicted].sum(axis=0))
                updates += 1
            accumulated += weight
    average = accumulated / (STRUCTURED_EPOCHS * len(examples))

    def score(candidates):
        features = vectorize(candidates)
        return baseline(features) + features @ average[:-1] + average[-1]

    return score, updates


def summary(cases, sets):
    counts = defaultdict(lambda: dict(requests=0, exact=0, missed=0, extra=0, rejected=0))
    family = defaultdict(list)
    for case in cases:
        group = counts[case["kind"]]
        predicted = sets[case["id"]]
        gold = set(case["gold"])
        group["requests"] += 1
        group["rejected"] += predicted is None
        correct = predicted is not None and predicted == gold
        group["exact"] += correct
        group["missed"] += len(gold - (predicted or set()))
        group["extra"] += len((predicted or set()) - gold)
        family[case["family"]].append(correct)
    pairs = [values for values in family.values() if len(values) == 3]
    return {"by_kind": dict(counts), "three_variant_families": len(pairs),
            "all_variants_correct": sum(all(values) for values in pairs)}


def evaluate(cases, panels, score=None):
    evaluated = {}
    for case in cases:
        identity = case["id"]
        candidates = panels[identity]
        if candidates is None:
            evaluated[identity] = None
        elif not candidates:
            evaluated[identity] = set()
        elif score is None:
            evaluated[identity] = set(case["gold"]) & {candidate.span for candidate in candidates}
        else:
            selected = non_overlapping(candidates, score(candidates))
            evaluated[identity] = selected if len(selected) <= 8 else None
    return summary(cases, evaluated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    initial_train = list(sentence_panel(TRAIN, "training", training=True))
    additional_training = list(comma_panel(TRAIN_PAIRS, "comma-train", training=True))
    fresh = list(comma_panel(DEV_PAIRS, "comma-dev", training=False))
    prior = [*sentence_panel(DEV, "development", training=False), *stress_panel()]
    train, development = [*initial_train, *additional_training], [*fresh, *prior]

    def task_keys(cases):
        return {normalized_state([{"role": "user", "content": case["content"][start:end]}])
                for case in cases for start, end in case["gold"]}

    if task_keys(train) & task_keys(development):
        raise ValueError("Task spans overlap the training and development panels")
    training_candidates, development_candidates = candidate_rows(train), candidate_rows(development)
    samples = [(candidate, candidate.span in row["gold"]) for row in train for candidate in training_candidates[row["id"]]]
    if sum(gold for _, gold in samples) != sum(len(row["gold"]) for row in train):
        raise ValueError("Training task spans exceed the punctuation candidate lattice")
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def vectors(candidates, use_context):
        local = encoded(model, tokenizer, [(item.text, None) for item in candidates], cache, args.device, limit)
        shape = np.asarray([(item.parts, item.before, item.after) for item in candidates], dtype=float) / MAX_ATOMS
        if not use_context:
            return np.concatenate((local, shape), axis=1)
        joint = encoded(model, tokenizer, [(item.text, item.context or None) for item in candidates], cache, args.device, limit)
        return np.concatenate((local, joint, shape), axis=1)

    candidates, targets = zip(*samples, strict=True)
    labels = np.asarray(targets)
    methods = {
        "candidate_oracle": None,
        "leading_verb_always_split": lambda rows: [int(item.parts == 1 and bool(LEADING.match(item.text))) for item in rows],
        "leading_verb_never_split": lambda rows: [int(not item.before and not item.after and bool(LEADING.match(item.text)))
                                                  for item in rows],
    }
    local_model = fit_relevance_scores(vectors(candidates, False), labels)
    context_model = fit_relevance_scores(vectors(candidates, True), labels)
    methods["local_spans"] = lambda rows: local_model(vectors(rows, False))
    methods["spans_with_context"] = lambda rows: context_model(vectors(rows, True))
    structured, updates = structured_scores(train, training_candidates, lambda rows: vectors(rows, True), context_model)
    methods["structured_spans_with_context"] = structured
    results = {name: {"new_comma_panel": evaluate(fresh, development_candidates, method),
                      "previous_panel": evaluate(prior, development_candidates, method)}
               for name, method in methods.items()}
    report = {"scope": "synthetic exact-span decoding on commas; offline; no routing actions or production readiness",
              "encoder_sha256": sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "fit_device": "cpu", "fit_precision": "fp64", "maximum_atomic_parts_per_sentence": MAX_ATOMS,
              "train_sha256": digest(train), "new_panel_sha256": digest(fresh), "previous_panel_sha256": digest(prior),
              "train_requests": len(train), "train_candidate_spans": len(samples), "results": results}
    report["structured_training"] = {"epochs": STRUCTURED_EPOCHS, "updates": updates, "step": STRUCTURED_STEP, "shuffle_seed": 73}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
