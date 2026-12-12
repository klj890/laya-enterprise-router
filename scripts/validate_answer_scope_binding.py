"""Replay synthetic object choices whose meaning depends on an earlier question."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from laya.common import serialize_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, structural, summarize
from validate_conversation_object_updates import Case, Event, KINDS, resolve
from validate_crossed_evidence_relevance import digest
from validate_frozen_encoder import fit_readout


FIRST = "〔甲〕"
SECOND = "〔乙〕"
OBJECT = "〔对象〕"
SEED = "已登记在办对象："
TRAIN = (
    (("这次实际办{}还是{}，请定一下？", "请勘误上一单，经办对象修正成{}还是{}？",
      "{}和{}中，撤销哪个对象的签批？", "抄一下去年报表中选择的是{}还是{}？"),
     ("就办{}。", "{}可以留在观察名单，先不决定。")),
    (("{}、{}哪个已经正式通过审批？", "前一个项目选错了，请在{}和{}里给出替代项？",
      "在{}和{}中，作废哪项已签决定？", "做个假设，{}与{}任选其一填模拟单？"),
     ("我选定{}。", "我只是举个例子，用{}当示范。")),
    (("请指出本次定稿用{}或{}？", "请改掉先前的决定，新的经办项在{}和{}里选哪个？",
      "请收回对{}或{}中哪一项的认可？", "样稿里填了{}还是{}，请照录？"),
     ("按{}。", "我只是猜测可能是{}，等签字后再办。")),
    (("现场批准的对象是{}还是{}？", "{}和{}哪项替换刚才误填的对象？",
      "请删掉{}或{}的已选状态，具体是哪项？", "前台培训投影片举的是{}还是{}？"),
     ("是{}。", "我只看到一处提及{}。")),
    (("生效单的对象请从{}和{}两项确定？", "刚才核错项目，更新后应走{}还是{}？",
      "请从{}和{}中挑出需要注销确认的那项？", "旧练习册用{}还是{}作过占位？"),
     ("用{}这一项。", "提到的是{}，批准结果我没有。")),
    (("到底落实{}那行还是{}那行？", "上一条审批对象已报错，实际应{}还是{}？",
      "{}和{}，请说你要撤下的批准项目？", "假如演练需要填一行，{}和{}你会写哪行？"),
     ("这里填{}。", "若是{}也说得通，我还要再核实。")),
    (("本单现在确认{}还是{}？", "请改签当前对象，现选{}还是{}？",
      "{}和{}哪个原先的入选决定要撤掉？", "去年的归档件选择了{}还是{}？"),
     ("取{}。", "{}只是备选，我没说定。")),
    (("手续执行前要确定{}或{}，是哪一个？", "原先编号串单，应该改成{}还是{}？",
      "{}或{}哪个对象此前的核定不再有效？", "引用历史明细时写的是{}或{}哪一个？"),
     ("实际落到{}。", "{}的说法只作参考，我没确认。")),
    (("这个申请已经定了{}或{}中的哪项？", "原来的选择作废，新表填{}还是{}？",
      "撤掉{}或{}那一项的授权，指的是哪项？", "旧单只用于回顾，里面填{}还是{}？"),
     ("写{}。", "如果后来是{}，我再补一条正式说明。")),
    (("本次决定落在{}或{}，请直接给出名字？", "重新签发后，{}和{}哪项接替前项？",
      "已定项目中，{}还是{}要退回待定？", "讲义里示意的是{}还是{}？"),
     ("填的是{}。", "手头只有{}的候选记录，是否执行尚不清楚。")),
)
FRESH = (
    ("dials", "查这件指针组件的复验周期。", ("银缘盘", "宽刻盘"),
     ("实单最后圈中了{}或{}，请读出已生效的那一栏？", "上一张单圈错了，下发的新项从{}、{}中选哪项？",
      "你要销掉{}或{}的入列章，请指明其中一项？", "墙上展示的往年工票印的是{}还是{}？"),
     ("写{}这行。", "草拟栏看见过{}，它最终落章没有我不知道。")),
    ("floor", "核对这处地板保养需要的用具。", ("浅榆面", "松拼面"),
     ("这单验过章的材质取{}还是{}？", "原工票登记串了，请报{}和{}中真正进场的一项？",
      "在{}和{}里，哪一条入场意见需要取消效力？", "如果做一道供学员练手的示例，填{}还是{}？"),
     ("填成{}。", "样本里有{}这项，实际用材留着以后定。")),
    ("stencils", "说明这批刻版如何存放。", ("厚纹版", "开角版"),
     ("真正进入本次制作的是{}还是{}？", "前一版对象写反了，请以{}或{}之一顶替？",
      "{}和{}哪个用版意见应从正式清单移出？", "旧学徒笔记抄到的是{}还是{}？"),
     ("落在{}名下。", "只是转述曾提起的{}，我还没有收到实单。")),
    ("knobs", "核对本件旋钮出厂需要的防护。", ("偏柄钮", "圆裙钮"),
     ("从{}、{}里读出这件单据已经落实的型号？", "刚报的那个先划掉，现在选{}还是{}？",
      "从在办名单移除{}或{}，实际移除哪一个？", "画练习图纸时假定用{}还是{}？"),
     ("归到{}。", "{}先搁在候选栏，不能当审批结果看。")),
    ("frames", "按适用办法核对这个框架的封条。", ("绒边框", "窄扣框"),
     ("放行台规定本件进{}或{}，你手里签过的是哪项？", "前单写的是错误对象，出厂项应重新落到{}还是{}？",
      "请告知哪项许可作废，{}还是{}？", "早前的对照说明以{}或{}哪个作例子？"),
     ("登记{}。", "{}还在待批准页，有记录但没有决定。")),
    ("levers", "找出本次拉杆维护要用的润滑材料。", ("锁臂杆", "弹扣杆"),
     ("这轮真正在做的项目是{}或{}中的哪项？", "上一个对象当作误录，这单交给{}还是{}？",
      "把先前批准的一个对象勾销，选{}还是{}？", "请说回顾表里的旧任务是{}或{}哪一项？"),
     ("走{}。", "也许会用{}，得等主管回单。")),
    ("pods-new", "核对这批运输舱加固所需的衬块。", ("透气舱", "带轨舱"),
     ("要装车的型号，{}和{}哪项已签？", "原签的舱型与实单不符，最后改走{}或{}哪一项？",
      "先前入选的{}和{}，哪项收回过审意见？", "要重画一张假想路线图，图中先填{}还是{}？"),
     ("在单上填{}。", "预填框里只有{}，我查不到最终确认。")),
    ("reeds", "说明这款簧片要用哪个规格的夹具。", ("铜尾片", "弧脚片"),
     ("这次正式归入{}还是{}？", "{}与{}里，请报接替旧选择的真正归入项？",
      "请撤掉{}或{}在本批的已确认状态，你指的是哪个？", "旧刊里的样图描绘的是{}或{}哪一项？"),
     ("就是{}。", "我记得看过{}那栏，准确项请等回执。")),
)


def normalize(text):
    return normalized_state([{"role": "user", "content": text}])


def audit_inputs():
    def parts(groups):
        prompts = [normalize(text.format(FIRST, SECOND)) for questions, _ in groups for text in questions]
        replies = [normalize(text.format(OBJECT)) for _, answers in groups for text in answers]
        return set(prompts), set(replies)

    train_prompts, train_replies = parts(TRAIN)
    dev_prompts, dev_replies = parts([(questions, replies) for _, _, _, questions, replies in FRESH])
    if train_prompts & dev_prompts or train_replies & dev_replies:
        raise ValueError("Anonymized questions or answers occur in both partitions")
    names = [name for _, _, options, _, _ in FRESH for name in options]
    if any(left in right for left in names for right in names if left != right) or len(set(names)) != len(names):
        raise ValueError("Object names collide across synthetic families")
    return {"train_questions": len(train_prompts), "train_answers": len(train_replies),
            "development_questions": len(dev_prompts), "development_answers": len(dev_replies)}


def fit(encode):
    prompts, answers, pairs = [], [], []
    for questions, replies in TRAIN:
        named_answers = [reply.format(OBJECT) for reply in replies]
        for kind, question in zip(KINDS, questions, strict=True):
            prompt = question.format(FIRST, SECOND)
            prompts.append(((prompt, None), kind))
            pairs.extend(((answer, prompt), kind if selected else "inert")
                         for selected, answer in zip((True, False), named_answers, strict=True))
        answers.extend(((answer, None), kind)
                       for kind, answer in zip(("selected", "uncommitted"), named_answers, strict=True))
    reply_rows = [((answer, None), kind) for (answer, _), kind in pairs]

    def predictor(items, labels):
        keys = [keys for keys, _ in items]
        rows = [{"label": label, "request_id": str(index)} for index, (_, label) in enumerate(items)]
        readout = fit_readout(encode(keys).astype(np.float64), rows, labels=labels)

        def predict(keys):
            return [labels[index] for index in readout(encode(keys).astype(np.float64)).argmax(axis=1)]

        return predict

    return {"prompt": predictor(prompts, KINDS), "stance": predictor(answers, ("selected", "uncommitted")),
            "joint": predictor(pairs, KINDS), "reply": predictor(reply_rows, KINDS)}


def development():
    for family_index, (family, task, options, questions, replies) in enumerate(FRESH):
        for first, second in (options, options[::-1]):
            for kind, question in zip(KINDS, questions, strict=True):
                earlier = Event("assistant", questions[(KINDS.index(kind) + 1) % len(KINDS)].format(first, second), "frame")
                frame = Event("assistant", question.format(first, second), "frame")
                for selected, reply in zip((True, False), replies, strict=True):
                    observed = kind if selected else "inert"
                    answer = Event("user", reply.format(second), observed)
                    for initial in (None, first, second):
                        history = [Event("user", SEED + initial + "。", "seed")] if initial else []
                        history.extend((earlier, frame, answer))
                        expected = {
                            "confirm": second if initial in (None, second) else None,
                            "replace": second,
                            "withdraw": None if initial == second else initial,
                            "inert": initial,
                        }[observed]
                        variant = f"{kind}:{'selected' if selected else 'uncommitted'}"
                        provided = (options[(family_index + int(selected)) % 2],)
                        yield Case(family, variant, task, options, tuple(history), provided, expected)


def panels(tokenizer, cases):
    single = {f"single-{index}": (case,) for index, case in enumerate(cases)}
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    families = sorted(grouped)
    result = {"single": single}
    maximum = 0
    for size in (2, 4, 8):
        requests = {}
        for index in range(12):
            identity = f"scope-{size}-{index}"
            rng = random.Random(digest(identity))
            members = [rng.choice(grouped[family]) for family in rng.sample(families, size)]
            queues = [list(case.history) for case in members]
            history = []
            while active := [queue for queue in queues if queue]:
                history.append(rng.choice(active).pop(0))
            tasks = [case.task for case in members]
            content = request_text(tasks, [])
            structural(tokenizer, content, tasks)
            state = [{"role": event.role, "content": event.text} for event in history]
            state.append({"role": "user", "content": content})
            maximum = max(maximum, len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"]))
            requests[identity] = tuple(replace(case, history=tuple(history)) for case in members)
        result[f"grouped_{size}"] = requests
    return result, maximum


def answer_context(case):
    recent = None
    scoped = None
    for event in case.history:
        if event.role == "assistant" and event.text.endswith("？"):
            recent = event
            if all(name in event.text for name in case.options):
                scoped = event
        if (event.role == "user" and not event.text.startswith(SEED)
                and sum(name in event.text for name in case.options) == 1):
            return event, recent, scoped
    raise ValueError(f"No answer in {case.family}")


def neutral_question(text, option_sets):
    for options in option_sets:
        if all(name in text for name in options):
            first, second = sorted(options, key=text.index)
            return text.replace(first, FIRST).replace(second, SECOND)
    raise ValueError("No recognizable candidate list in question")


def score(panels, readouts):
    report = {}
    for split, requests in panels.items():
        rows = []
        answer_metrics = []
        for identity, members in requests.items():
            option_sets = [case.options for case in members]
            for index, case in enumerate(members):
                answer, last, scoped = answer_context(case)
                target = next(name for name in case.options if name in answer.text)
                if scoped is None or last is None:
                    raise ValueError("Same-object question disappeared in replay")
                expected = case.action(case.current)
                rows.append({"id": f"{identity}:{index}", "request_id": identity, "label": expected,
                             "expected_execution": "direct" if expected == "skip" else expected})
                answer_metrics.append((case, answer, answer.text.replace(target, OBJECT),
                                       neutral_question(last.text, option_sets),
                                       neutral_question(scoped.text, option_sets), last is scoped))
        replies = [item[2] for item in answer_metrics]
        scopes = [item[4] for item in answer_metrics]
        reply_only = readouts["reply"]([(reply, None) for reply in replies])
        prompt_only = readouts["prompt"]([(scope, None) for scope in scopes])
        stance = readouts["stance"]([(reply, None) for reply in replies])
        last_pairs = [(item[2], item[3]) for item in answer_metrics]
        last_prompt_types = readouts["prompt"]([(prompt, None) for _, prompt in last_pairs])
        arms = {
            "reply_only": reply_only,
            "scoped_question_only": prompt_only,
            "joint_with_last_question": readouts["joint"](last_pairs),
            "joint_with_same_object_question": readouts["joint"](list(zip(replies, scopes, strict=True))),
            "factorized_last_question": [kind if status == "selected" else "inert"
                                         for kind, status in zip(last_prompt_types, stance, strict=True)],
            "factorized_same_object_question": [kind if status == "selected" else "inert"
                                                for kind, status in zip(prompt_only, stance, strict=True)],
            "reference": [item[1].kind for item in answer_metrics],
        }
        results = {}
        for arm, predictions in arms.items():
            actions = []
            outcome = defaultdict(Counter)
            for (case, answer, *_), predicted in zip(answer_metrics, predictions, strict=True):
                def classify(event):
                    return "confirm" if event.text.startswith(SEED) else predicted if event is answer else "inert"

                binding = resolve(case.history, case.options, classify, "chronological")
                action = case.action(binding)
                actions.append(action)
                outcome[case.variant].update(total=1, evidence_correct=predicted == answer.kind,
                                             binding_correct=binding == case.current, action_correct=action == case.action(case.current),
                                             wrong_object_selected=binding is not None and binding != case.current)
            totals = Counter()
            for slice_counts in outcome.values():
                totals.update(slice_counts)
            summary = summarize(rows, actions)
            results[arm] = {"totals": totals, "correct_requests": summary["correct_requests"],
                            "requests": summary["requests"],
                            "action_only": {metric: {key: summary["actions"][metric][key] for key in ("numerator", "denominator")}
                                            for metric in ("retrieve_recall", "skip_correct", "clarify_recall", "nonrag_rag_misfire")}}
            if split == "single":
                results[arm]["by_variant"] = dict(outcome)
        if results["reference"]["totals"]["binding_correct"] != len(rows):
            raise ValueError("Reference scoped replay failed")
        report[split] = {
            "last_question_matches_scope": sum(entry[5] for entry in answer_metrics),
            "cases": len(rows), "results": results,
            "sha256": digest({identity: [asdict(case) for case in members] for identity, members in requests.items()}),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    audit = audit_inputs()
    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    evaluation, maximum = panels(segmentation, list(development()))
    if maximum > 4096:
        raise ValueError("Grouped conversation exceeds the context contract")
    report = {"scope": "synthetic development; supplied candidate names/rule coverage/optional initial object; no serving changes",
              "encoder_sha256": sha, "encoder_device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "fit_device": "cpu", "fit_precision": "fp64", "training_sha256": digest(TRAIN), "development_sha256": digest(FRESH),
              "training_families": len(TRAIN), "development_families": len(FRESH), "training_joint_rows": len(TRAIN) * 8,
              "max_grouped_conversation_tokens": maximum, "partition_audit": audit, "panels": score(evaluation, fit(encode))}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
