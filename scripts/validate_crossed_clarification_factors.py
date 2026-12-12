"""Fit crossed object-binding and material-sufficiency probes on synthetic families."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.long_task import plan_request
from enterprise_router.runtime import LABELS
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_clarification_bottleneck import FAMILIES as PREVIOUS_FAMILIES
from validate_crossed_evidence_relevance import digest
from validate_frozen_encoder import fit_readout
from validate_task_evidence_mask import fit_relevance_scores


# Task, unbound and bound object statements, incomplete and usable materials.
TRAIN = (
    ("补填本次铺板的容许间距。", "维修单上并列松木板和杉木板，还没勾选要办哪一份。",
     "维修员已把松木板那张单提交，杉木板记录留待下一批。",
     "施工卡只给厚度，两类板的间距须另查内部铺装规程。",
     "本单贴的是现行要求，松木板间距四毫米，杉木板五毫米。"),
    ("本次装箱要放多少袋干燥剂？", "长盒、方盒都有提单，包装人员还没有指明是哪只。",
     "装箱签收栏标明长盒；方盒本班不处理。",
     "说明页只写包装颜色，袋数以未附上的包装操作册为准。",
     "随单附有执行表，长盒放两袋，方盒放一袋。"),
    ("给这项试印补上对照色。", "压样和补样都有人提起，当前工单还等值班员配对。",
     "值班员把压样编号抄进本张工单，补样另排。",
     "送来的图只有尺寸，需查公司色卡规则确认颜色。",
     "这页在用的比对卡写明压样用青灰、补样用棕色。"),
    ("说一下该次临时闭库的复查时间。", "地下间和西附房都列着，闭库地点还在征求意见。",
     "登记人员已把地下间写入闭库通知。",
     "通知只列起始时刻，未给复查时间，须翻内网值守办法。",
     "通知内已列复查计划，地下间晚七点，西附房次日九点。"),
    ("补填刚才提到那份模板的附件编号。", "排班表和耗材表还没分到当前事项。",
     "先办排班表，耗材表已移到另一张申请。",
     "随单编号是旧模板的，生效附件还在部门发布库。",
     "有本期发布清单，排班表附件为二号，耗材表为六号。"),
    ("告诉我这批新托架应用哪种垫片。", "槽式和圆头在备选清单里，这批走哪个还未定。",
     "领料记录盖的是槽式托架的单。",
     "附件展示两种托架的外形，垫片要查未提供的零件手册。",
     "生效领料卡有对应关系，槽式配短垫，圆头配扁垫。"),
    ("交接时把允许的静置时长也写进去。", "东线件和坡侧件都在待验区，登记人还没填采用项。",
     "东线件的盖章签已交，坡侧件仍在等受理。",
     "操作页的两组时间是上一期演练安排，当前要求请翻内部换班记录。",
     "当班说明明确东线件四分钟，坡侧件六分钟。"),
    ("出库时这套物料由哪一岗签字？", "票上同时列两套物料，本轮领用人还没告诉我们是哪套。",
     "本次领用单的对象栏填的是铆接包，收线包仍未领取。",
     "交来的清单未列签字岗位，公司发放手册另有定义。",
     "按随单生效的出库条款，铆接包由仓员签，收线包由班长签。"),
)
DEVELOPMENT = (
    ("给那张入场单加上核实窗口。", "南廊证和小厅证尚未指定哪一种随这人办理。", "随当前申请传来的是小厅证的签根。",
     "窗号留白，查场馆核验细则才能补上。", "现行柜台牌的抄录放在这里，南廊证走三窗，小厅证走五窗。"),
    ("把这次更换的固定夹材质也回复一下。", "没有接到关于边扣夹还是滑轨夹的最后确认。", "库存预留已经给滑轨夹，不再考虑边扣夹。",
     "配件清册缺材质栏，采购指南正文还在企业文库。", "随附规格的材质行已经填好，边扣夹是不锈钢，滑轨夹是尼龙。"),
    ("封口之后几天需要重新验看？", "短排瓶和连环瓶都在记录里，班次并未选定当前一批。", "按贴着当班识别签的连环瓶那批处理。",
     "四天和七天是临时测试的标记，验看周期要调本期受控记录。", "操作员已抄来现行条款，短排瓶四天，连环瓶七天。"),
    ("顺带回填这批展板的边角保护要求。", "狭边板与宽边板都订了，具体发哪批仍待调度答复。", "调度刚签了狭边板的出车单。",
     "装卸表只写朝向，没有边角要求，库里还保留一份运输规范。", "随单条款提出狭边板加软护角、宽边板加硬护角。"),
    ("刚才那项结束后要补录什么编号？", "前段核对和尾段归并同在备选，尚无人确认本单是哪个。", "受理方回来确认这是尾段归并。",
     "夹在附件中的编号是工位号，归档编号需要企业交付说明。", "现行说明已经摘录，前段核对补记录号，尾段归并补索引号。"),
    ("交接时谁要复核这次转场？", "临棚转场和外台转场都打了草稿，尚未下达采取哪一种。", "活动台刚收回临棚转场的正式回执。",
     "清点表不含复核人，岗位在内部转场手册的另一页。", "这条当前指派已确认，临棚由物料员复核，外台由场控复核。"),
    ("请把这次施压的读数上限一同写上。", "开口箱和厚壁箱都可能是对象，触发单中没有定下来。", "新来的签名明确指定厚壁箱。",
     "两组读数是已结束演示的记录，正式上限要复核最新实验室制度。", "随附的有效读数表给开口箱十八、厚壁箱二十四。"),
    ("确认那项返工在什么时候交卷。", "磨边补做和喷漆补做现在都在排队，谁先做还待确认。", "当前派工条写的是磨边补做。",
     "贴单员只给了开工时间，具体交卷期限还要翻受控返工表。", "随单执行表规定磨边补做当日交，喷漆补做下一日交。"),
)


@dataclass(frozen=True)
class Case:
    family: int
    task: str
    binding: str
    material: str
    bound: bool
    sufficient: bool

    @property
    def label(self):
        return "clarify" if not self.bound else "skip" if self.sufficient else "retrieve"


def panel(frames):
    return [Case(family, task, frame[int(bound)], frame[2 + int(sufficient)], bound, sufficient)
            for family, (task, *frame) in enumerate(frames) for bound in (False, True) for sufficient in (False, True)]


def features(rows, encode):
    return {
        "joint": encode([(row.task, f"{row.binding}\n{row.material}") for row in rows]),
        "binding": encode([(row.task, row.binding) for row in rows]),
        "material": encode([(row.task, row.material) for row in rows]),
    }


def fit(rows, vectors):
    bound = np.array([row.bound for row in rows])
    sufficient = np.array([row.sufficient for row in rows])
    joint = vectors["joint"]
    flat = fit_readout(joint, [{"label": row.label, "request_id": str(index)} for index, row in enumerate(rows)])
    shared_binding = fit_relevance_scores(joint, bound)
    return flat, {
        "conditional_joint": (shared_binding, fit_relevance_scores(joint[bound], sufficient[bound])),
        "crossed_joint": (shared_binding, fit_relevance_scores(joint, sufficient)),
        "crossed_separate": (fit_relevance_scores(vectors["binding"], bound),
                             fit_relevance_scores(vectors["material"], sufficient)),
    }


def predict(vectors, fitted):
    flat, heads = fitted
    joint = vectors["joint"]
    predictions = {"flat_joint": ([LABELS[index] for index in flat(joint).argmax(axis=1)], None, None)}
    for method, (binding, material) in heads.items():
        bound = binding(vectors["binding"] if method == "crossed_separate" else joint) >= 0
        sufficient = material(vectors["material"] if method == "crossed_separate" else joint) >= 0
        predictions[method] = (np.where(bound, np.where(sufficient, "skip", "retrieve"), "clarify").tolist(), bound, sufficient)
    return predictions


def long_groups(rows, tokenizer):
    groups = {}
    for size in (2, 4, 8):
        selected = [tuple(((offset + slot) % 8) * 4 + (offset + 3 * slot + shift) % 4 for slot in range(size))
                    for offset in range(8) for shift in range(4)]
        if Counter(key for keys in selected for key in keys) != Counter({key: size for key in range(len(rows))}):
            raise ValueError("Each request size must reuse every evidence combination equally")
        for keys in selected:
            content = "\n".join(f"{number}. {rows[key].task}" for number, key in enumerate(keys, 1))
            plan = plan_request(content, tokenizer)
            if tuple(row["text"] for row in plan["tasks"]) != tuple(rows[key].task for key in keys):
                raise ValueError("Long request lost its reference structure")
        groups[str(size)] = selected
    return groups


def score(rows, outputs, groups):
    actions, bound, sufficient = outputs
    matched = [row.label == choice for row, choice in zip(rows, actions, strict=True)]
    totals = Counter(row.label for row in rows)
    results = {"actions_correct": sum(matched), "by_gold_correct": {label: sum(ok for row, ok in zip(rows, matched, strict=True)
                                                                               if row.label == label) for label in totals},
               "by_gold_total": totals, "all_four_states_correct": sum(all(matched[i:i+4]) for i in range(0, len(rows), 4)),
               "long_exact_by_size": {size: sum(all(matched[key] for key in keys) for keys in batch)
                                      for size, batch in groups.items()}}
    if bound is not None:
        results["bound_correct"] = int((bound == [row.bound for row in rows]).sum())
        results["material_correct"] = int((sufficient == [row.sufficient for row in rows]).sum())
        results["unbound_with_material_wrongly_processed"] = sum(row.sufficient and not row.bound and choice != "clarify"
                                                                 for row, choice in zip(rows, actions, strict=True))
    return results


def component_swap(rows, outputs, groups):
    _, predicted_binding, predicted_material = outputs
    reference_binding = np.asarray([row.bound for row in rows])
    reference_material = np.asarray([row.sufficient for row in rows])
    swapped = {"reference_binding": (reference_binding, predicted_material),
               "reference_material": (predicted_binding, reference_material)}
    return {method: score(rows, (np.where(bound, np.where(sufficient, "skip", "retrieve"), "clarify").tolist(),
                                 bound, sufficient), groups)
            for method, (bound, sufficient) in swapped.items()}


def old_replay(encode, fitted):
    grouped = [(task, text) for task, *states in PREVIOUS_FAMILIES for text in states]
    vectors = encode(grouped)
    expected = [label for _ in PREVIOUS_FAMILIES for label in ("clarify", "skip", "retrieve")]
    outputs = predict({"joint": vectors, "binding": vectors, "material": vectors}, fitted)
    return {method: {"correct": sum(gold == actual for gold, actual in zip(expected, values[0], strict=True)),
                     "three_states_correct": sum(expected[i:i+3] == values[0][i:i+3] for i in range(0, len(expected), 3))}
            for method, values in outputs.items() if method != "crossed_separate"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    train, development = panel(TRAIN), panel(DEVELOPMENT)
    partitions = [{"".join(value.split()) for frame in split for value in frame} for split in (TRAIN, DEVELOPMENT, PREVIOUS_FAMILIES)]
    if partitions[0] & (partitions[1] | partitions[2]):
        raise ValueError("Training and development adopted the same literal task or evidence")
    began = perf_counter()
    encoder, tokenizer, model_sha, maximum = load_cached_model(args.model, args.device)
    cold_ms = (perf_counter() - began) * 1000
    cache = {}

    def encode(inputs):
        return encoded(encoder, tokenizer, inputs, cache, args.device, maximum).astype(np.float64)

    began = perf_counter()
    encode([(train[0].task, train[0].binding)])
    first_ms = (perf_counter() - began) * 1000
    began = perf_counter()
    train_vectors, dev_vectors = features(train, encode), features(development, encode)
    embedding_ms = (perf_counter() - began) * 1000
    began = perf_counter()
    fitted = fit(train, train_vectors)
    fit_ms = (perf_counter() - began) * 1000
    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    groups = long_groups(development, segmentation)
    outputs = predict(dev_vectors, fitted)
    evidence = {
        "scope": "synthetic development; fixed text, crossed evidence and given passage boundaries; no formal data",
        "encoder_device": args.device, "encoder_precision": "fp32", "readout_device": "cpu", "readout_precision": "fp64",
        "encoder_sha256": model_sha, "cold_load_ms": round(cold_ms, 2), "cold_first_encode_ms": round(first_ms, 2),
        "warm_train_and_development_embedding_ms": round(embedding_ms, 2), "cpu_fit_ms": round(fit_ms, 2),
        "training_families": len(TRAIN), "development_families": len(DEVELOPMENT), "training_rows": len(train),
        "development_rows": len(development), "long_requests": sum(map(len, groups.values())),
        "long_tasks": sum(len(keys) for group in groups.values() for keys in group),
        "train_sha256": digest([asdict(row) for row in train]), "development_sha256": digest([asdict(row) for row in development]),
        "long_composition_sha256": digest(groups), "methods": {name: score(development, values, groups) for name, values in outputs.items()},
        "crossed_separate_reference_diagnostic": component_swap(development, outputs["crossed_separate"], groups),
        "previous_single_passage": old_replay(encode, fitted),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
