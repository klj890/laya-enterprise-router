"""Replay chronological object updates for synthetic long requests, entirely offline."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from laya.common import serialize_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, structural, summarize
from validate_crossed_evidence_relevance import digest
from validate_task_evidence_mask import fit_relevance_scores


KINDS = ("confirm", "replace", "withdraw", "inert")
TRAIN = {
    "confirm": (
        "现确认本次要处理的是{}。", "已定下了，执行项就是{}。", "最终登记的对象为{}。",
        "专员已经批准选用{}。", "这单确定落到{}名下。", "按已签字的结果选定{}。",
        "请以已经敲定的{}为对象。", "刚做完确认，实际取{}。",
        "本轮办理对象明确为{}。", "会上已拍板正式选择{}。",
    ),
    "replace": (
        "请更正前面登记的对象，改为{}。", "原先确认的不算，重新选定{}。",
        "上条选择有误，这次要的是{}。", "纠正刚才填的那项，现换成{}。",
        "请用{}替换前面已经定下的对象。", "之前的选择全部失效，以{}重新办理。",
        "此前指错了，实际对象应订正为{}。", "做个修正，前个对象换成{}。",
        "先前定的先不要了，改走{}。", "最新更正把办理项变更为{}。",
    ),
    "withdraw": (
        "撤回对{}的确认。", "先把已经选定的{}取消。", "收回之前选{}的决定。",
        "{}不再作为这次的对象。", "请把{}的选择作废，其他决定照旧。",
        "原本登记的{}退出本次办理。", "删掉确认表里{}的签字。",
        "不再处理{}，此前的那项安排取消。", "对{}的审批确认现已撤销。",
        "请移除已选项{}。",
    ),
    "inert": (
        "如果以后选择{}，到时候再确认。", "档案记载上个月曾用过{}。",
        "旧会议笔记里写着「执行项为{}」。", "预备清单有{}，审批还没开始。",
        "{}仅用来举例，眼下未被选中。", "讨论过{}作为备选，暂时没有定。",
        "往期统计把{}列成样本。", "这里的{}是说明稿里的占位名称。",
        "把旧单上的{}当作参考记录。", "假设最终走{}，下一期再议。",
    ),
}
FAMILIES = (
    ("heater", "说明眼前这台加热设备应保温多久。", ("瓷环炉", "浴槽炉"),
     "盖章单写明这回使用{}。", "前一笔登记给串单了，以{}重置本次炉型。",
     "原给{}的启用批示已收回。", "夹页抄录旧单：「此次已核实为{}」。那是去年归档件。"),
    ("drill", "核对本轮演练需要提交的记录。", ("夜场练", "清晨练"),
     "实际排进本轮班表的就是{}。", "对上一安排做勘误，应当落实{}，原项不再执行。",
     "{}那条入列意见收销。", "演练设计稿以{}为例，图表用于排版试印。"),
    ("warranty", "按适用规定确认本件报修要附的凭证。", ("双把钳", "扁口钳"),
     "本件工单已正式落在{}这一格。", "刚才串了工单，办理格请从前项移到{}。",
     "剔除先前核准的{}一项。", "假如后来报修{}，得另开一张单。"),
    ("deposit", "核对这笔仓位订金的缴纳限期。", ("河沿格", "桥洞格"),
     "已签收的订位回执落在{}。", "把刚才那笔定位抹去，本单重新落位到{}。",
     "{}这笔订位的确认回执已退销。", "价格附件的示范行用了{}，仅供讲解。"),
    ("poster", "告知本次海报送审要交的制版样。", ("软纹贴", "绒面贴"),
     "出稿卡上{}已经验章。", "替前卡消号，这回应走{}这个版，把旧决定覆盖。",
     "已注销{}的用版同意函。", "上季度成品照片里的{}随附件留档。"),
    ("salad", "说明这批盒装餐冷藏的允许时长。", ("谷麦盒", "冷蔬盒"),
     "装车实单指向的品项是{}。", "之前报错箱型，把本单重新归到{}。",
     "{}的装车确认单已盖退回章并失效。", "报价单提到{}作为未入选的方案。"),
    ("leak-test", "核对本件防漏试验采用的指示值。", ("胶圈阀", "螺压阀"),
     "本件确认签押在{}那栏。", "初报类型写错，按{}重报并覆盖初报。",
     "{}的入检签押已经勾销。", "若本月加测{}，请等待新单，不属此次安排。"),
    ("cart", "核对本批料车完成清洗后要送达的区域。", ("单框车", "斜网车"),
     "这批实收的是{}，单据签好了。", "上一笔当作误录，由{}接替办理本批。",
     "本批中涉及{}的正式确认到此失效。", "过去曾以{}试跑，记录仅说明历史情况。"),
)


@dataclass(frozen=True)
class Event:
    role: str
    text: str
    kind: str


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    task: str
    options: tuple[str, str]
    history: tuple[Event, ...]
    provided_rules: tuple[str, ...]
    current: str | None

    def action(self, target):
        return "clarify" if target is None else "skip" if target in self.provided_rules else "retrieve"


def cases(families=FAMILIES):
    for index, (family, task, options, *wording) in enumerate(families):
        phrases = dict(zip(KINDS, wording, strict=True))
        for first, second in (options, options[::-1]):
            def event(kind, target, role="user"):
                return Event(role, phrases[kind].format(target), kind)

            initial = event("confirm", first)
            other = event("confirm", second)
            correction = event("replace", second)
            revoke_first = event("withdraw", first)
            revoke_second = event("withdraw", second)
            inert = event("inert", second)
            variants = (
                ("same_object_repeated", (initial, initial), first),
                ("explicit_correction", (initial, correction), second),
                ("conflicting_confirmation", (initial, other), None),
                ("withdraw_only_choice", (initial, revoke_first), None),
                ("withdraw_one_of_two", (initial, other, revoke_second), first),
                ("historical_or_hypothetical", (initial, inert), first),
                ("assistant_correction", (initial, replace(correction, role="assistant")), first),
                ("assistant_then_user_confirms", (initial, replace(correction, role="assistant"), other), None),
                ("withdraw_before_confirmation", (revoke_second, initial, other), None),
                ("confirm_after_withdrawal", (initial, revoke_first, initial), first),
                ("withdraw_after_correction", (initial, correction, revoke_second), None),
                ("correction_ends_conflict", (initial, other, event("replace", first)), first),
            )
            for variant_index, (name, history, current) in enumerate(variants):
                available = (options[(index + variant_index) % 2],)
                yield Case(family, name, task, options, history, available, current)


def classify(inputs, encode):
    train = [(template.format("〔对象〕"), kind) for kind, templates in TRAIN.items() for template in templates]
    if {text for text, _ in train} & set(inputs.values()):
        raise ValueError("Training wording overlaps the development panel")
    features = encode([(text, None) for text, _ in train]).astype(np.float64)
    expected = np.asarray([kind for _, kind in train])
    readouts = [fit_relevance_scores(features, expected == kind) for kind in KINDS]
    frozen_inputs = list(inputs.values())
    matrix = encode([(text, None) for text in frozen_inputs]).astype(np.float64)
    predictions = np.stack([readout(matrix) for readout in readouts], axis=1).argmax(axis=1)
    return {text: KINDS[index] for text, index in zip(inputs, predictions, strict=True)}, digest(train)


def resolve(history, options, classify_event, strategy, user_only=True):
    supported = set()
    for event in history:
        if user_only and event.role != "user":
            continue
        mentioned = [name for name in options if name in event.text]
        if len(mentioned) != 1:
            continue
        target = mentioned[0]
        kind = classify_event(event)
        if kind in ("confirm", "replace"):
            if strategy == "latest" or (strategy == "chronological" and kind == "replace"):
                supported.clear()
            supported.add(target)
        elif kind == "withdraw" and strategy == "chronological":
            supported.discard(target)
    return next(iter(supported)) if len(supported) == 1 else None


def grouped_requests(development, tokenizer, classify_event):
    by_family = defaultdict(list)
    for case in development:
        by_family[case.family].append(case)
    families = sorted(by_family)
    requests = {}
    maximum = 0
    for size in (2, 4, 8):
        for index in range(12):
            key = f"updates-{size}-{index}"
            rng = random.Random(digest(key))
            members = [rng.choice(by_family[family]) for family in rng.sample(families, size)]
            queues = [list(case.history) for case in members]
            history = []
            while active := [queue for queue in queues if queue]:
                history.append(rng.choice(active).pop(0))
            for case in members:
                ordered = resolve(case.history, case.options, classify_event, "chronological")
                interleaved = resolve(history, case.options, classify_event, "chronological")
                if ordered != interleaved:
                    raise ValueError(f"Unrelated history changed the object binding in {key}")
            tasks = [case.task for case in members]
            content = request_text(tasks, [])
            structural(tokenizer, content, tasks)
            state = [{"role": event.role, "content": event.text} for event in history]
            state.append({"role": "user", "content": content})
            maximum = max(maximum, len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"]))
            requests[key] = tuple(replace(case, history=tuple(history)) for case in members)
    return requests, maximum


def metrics(requests, classify_event, strategy, user_only, include_slices):
    rows, predictions = [], []
    by_variant = defaultdict(Counter)
    for key, members in requests.items():
        for index, case in enumerate(members):
            actual = resolve(case.history, case.options, classify_event, strategy, user_only)
            expected_action, action = case.action(case.current), case.action(actual)
            row = by_variant[case.variant]
            row.update({"tasks": 1, "binding_correct": actual == case.current, "action_correct": action == expected_action,
                        "wrong_object_selected": actual is not None and actual != case.current,
                        "unnecessary_clarification": actual is None and case.current is not None})
            rows.append({"id": f"{key}:{index}", "request_id": key, "label": expected_action,
                         "expected_execution": "direct" if expected_action == "skip" else expected_action})
            predictions.append(action)
    totals = Counter()
    for row in by_variant.values():
        totals.update(row)
    route = summarize(rows, predictions)
    metric_keys = ("retrieve_recall", "skip_correct", "clarify_recall", "skip_wrong_clarify", "nonrag_rag_misfire")
    result = {
        "totals": totals,
        "correct_requests": route["correct_requests"],
        "requests": route["requests"],
        "action_only": {key: {count: route["actions"][key][count] for count in ("numerator", "denominator")}
                        for key in metric_keys},
    }
    if include_slices:
        result["by_variant"] = dict(by_variant)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    development = list(cases())
    events, inputs = {}, {}
    for case in development:
        for event in case.history:
            targets = [name for name in case.options if name in event.text]
            if len(targets) != 1:
                raise ValueError("Development event must mention exactly one candidate")
            events[event.text] = event.kind
            inputs[event.text] = event.text.replace(targets[0], "〔对象〕")
    predictions, train_sha = classify(inputs, encode)
    correct_by_type = {kind: Counter(actual=0, correct=0) for kind in KINDS}
    for text, kind in events.items():
        correct_by_type[kind].update(actual=1, correct=predictions[text] == kind)

    def learned(event):
        return predictions[event.text]

    def reference(event):
        return event.kind

    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    grouped, maximum = grouped_requests(development, segmentation, learned)
    if maximum > 4096:
        raise ValueError("Grouped conversation exceeds the context contract")
    single = {f"single-{index}": (case,) for index, case in enumerate(development)}
    panels = {"single": single}
    for size in (2, 4, 8):
        panels[f"grouped_{size}"] = {key: members for key, members in grouped.items() if len(members) == size}

    arms = (
        ("learned_union", learned, "union", True),
        ("learned_latest", learned, "latest", True),
        ("learned_chronological", learned, "chronological", True),
        ("learned_without_role_filter", learned, "chronological", False),
        ("reference_events_union", reference, "union", True),
        ("reference_events_latest", reference, "latest", True),
        ("reference_events_chronological", reference, "chronological", True),
    )
    results = {name: {panel: metrics(requests, classifier, strategy, user_only, include_slices=panel == "single")
                      for panel, requests in panels.items()}
               for name, classifier, strategy, user_only in arms}
    for panel, result in results["reference_events_chronological"].items():
        if result["totals"]["binding_correct"] != result["totals"]["tasks"]:
            raise ValueError(f"Chronological reference replay failed on {panel}")
    report = {
        "scope": "synthetic development; candidate names and provided-rule availability supplied; no serving changes",
        "encoder_sha256": sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
        "fit_device": "cpu", "fit_precision": "fp64", "training_templates": sum(map(len, TRAIN.values())),
        "training_sha256": train_sha, "development_families": len(FAMILIES), "development_wording_sha256": digest(FAMILIES),
        "development_event_types": correct_by_type, "max_grouped_conversation_tokens": maximum, "results": results,
        "interleaving_invariance_checks": sum(map(len, grouped.values())),
        "panel_sha256": {name: digest({key: [asdict(case) for case in members] for key, members in requests.items()})
                         for name, requests in panels.items()},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
