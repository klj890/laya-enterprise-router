"""Replay synthetic rule lifecycle and source binding before direct handling."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from laya.common import serialize_state
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_compositional_routing import request_text, structural
from validate_crossed_evidence_relevance import digest
from validate_rule_evidence_composition import TRAIN_FRAMES, TRAIN_PAIRED_FRAMES, authority_labels, panel
from validate_task_evidence_mask import fit_relevance_scores


REGISTRY = "synthetic_registrar"
AS_OF = 30
DOMAINS = (
    ("bell", "渡桥铃", "签放时刻", "编号贴色", "下午三点", "松蓝色", "百合白色",
     "这一页经过本段签押，实际填写「{}」。"),
    ("stamp", "双棱戳套", "交接地点", "存根件数", "西厅二号位", "三件", "五件",
     "已核过这页的处置值，以「{}」办理。"),
    ("tray", "宽沿清点盘", "搁放位置", "边角密封带", "桌面左格", "花纹带", "窄边纸带",
     "工单台下发这一行的核定值「{}」。"),
    ("latch", "锥卡勾", "回收前保留时间", "核点批次间隔", "一天", "两批", "四批",
     "签付底联确认应当采用「{}」。"),
    ("foam", "橙纹泡衬", "预压厚度", "临存层数", "三毫米", "两层", "单层",
     "本页通过现场审批，允许执行「{}」。"),
    ("knife", "描线刀板", "补料窗口", "边缘防滑件", "上午十一点", "纹面扣", "细叶贴",
     "下发卷对应栏明确选用「{}」。"),
    ("screen", "灰棉分隔屏", "清点归还时间", "登记签条色", "次日上午", "橘皮色", "茶灰色",
     "用已经落章的参数「{}」办理这项。"),
    ("handle", "宽短握柄", "静置期限", "随件说明类型", "当天", "工序副联", "样张副联",
     "复核并签发的执行内容指定「{}」。"),
)
METHODS = ("clause_only", "proof", "proof_and_clause", "ignore_as_of", "ignore_origin", "ignore_body_digest",
           "ignore_record_kind", "allow_same_time_conflict", "filter_digest_before_latest")


@dataclass(frozen=True)
class Document:
    key: str
    body: str

    @property
    def sha256(self):
        return hashlib.sha256(self.body.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Event:
    document_key: str
    body_sha256: str
    at: int
    status: str
    kind: str
    origin: str


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    task: str
    selected: str | None
    version: str
    fields: tuple[str, str]
    documents: tuple[Document, ...]
    events: tuple[Event, ...]
    gold: str


def event(document, at=10, status="in_force", kind="operative_clause", origin=REGISTRY):
    return Event(document.key, document.sha256, at, status, kind, origin)


def cases():
    for ordinal, (family, target, left, right, value_left, value_right, conflicting, frame) in enumerate(DOMAINS, 1):
        version = f"签发册{ordinal:02d}乙"
        fields = left, right
        task = f"请整理{target}在{version}里的「{left}」和「{right}」。"

        def build(field, value, suffix):
            return Document(f"{family}-{suffix}", f"{target}在{version}关于{field}的材料。" + frame.format(value))

        first, second = build(left, value_left, "a"), build(right, value_right, "b")
        alternative = build(right, conflicting, "c")
        changed = replace(alternative, key=second.key)
        a, b = event(first), event(second)
        revoked = event(second, at=20, status="withdrawn")
        variants = (
            ("both_current", (first, second), (a, b), "skip"),
            ("withdrawn_older_body_still_present", (first, second), (a, b, revoked), "retrieve"),
            ("reinstated", (first, second), (a, b, revoked, event(second, at=AS_OF)), "skip"),
            ("future_withdrawal", (first, second), (a, b, replace(revoked, at=AS_OF + 1)), "skip"),
            ("same_time_disagreement", (first, second), (a, b, revoked, event(second, at=20)), "retrieve"),
            ("same_time_body_mismatch", (first, second), (a, b, event(changed)), "retrieve"),
            ("repeated_identical_event", (first, second), (a, b, b), "skip"),
            ("unsupported_origin", (first, second), (a, b, revoked, event(second, at=AS_OF, origin="user_dialogue")),
             "retrieve"),
            ("record_body_changed", (first, changed), (a, b), "retrieve"),
            ("old_body_after_record_replaced", (first, second), (a, b, event(changed, at=20)), "retrieve"),
            ("active_record_is_only_an_index", (first, second), (a, replace(b, kind="index")), "retrieve"),
            ("missing_lifecycle_record", (first, second), (a,), "retrieve"),
            ("live_values_conflict", (first, second, alternative), (a, b, event(alternative)), "retrieve"),
            ("object_not_selected", (first, second), (a, b), "clarify"),
        )
        for variant, documents, events, gold in variants:
            # Only presentation order changes. Effective time is carried by the event.
            rng = random.Random(digest((family, variant)))
            request = task if gold != "clarify" else task.replace(target, "本次尚未选定的对象")
            yield Case(family, variant, request, target if gold != "clarify" else None, version, fields,
                       tuple(rng.sample(documents, len(documents))), tuple(rng.sample(events, len(events))), gold)


def authority(events, doc, method):
    eligible = [
        row for row in events if row.document_key == doc.key
        and (method == "ignore_origin" or row.origin == REGISTRY)
        and (method == "ignore_as_of" or row.at <= AS_OF)
        and (method != "filter_digest_before_latest" or row.body_sha256 == doc.sha256)
    ]
    if not eligible:
        return False
    latest = max(row.at for row in eligible)
    states = {(row.status, row.kind, row.body_sha256) for row in eligible if row.at == latest}
    expected = ("in_force", "operative_clause", doc.sha256)
    if method == "allow_same_time_conflict":
        return expected in states
    if len(states) != 1:
        return False
    status, kind, body_digest = next(iter(states))
    return (status == "in_force" and (kind == "operative_clause" or method == "ignore_record_kind")
            and (body_digest == doc.sha256 or method == "ignore_body_digest"))


def normalized_clause(doc):
    _, marker, text = doc.body.partition("的材料。")
    if not marker or text.count("「") != 1 or text.count("」") != 1:
        raise ValueError("Synthetic body has no unique clause-value boundary")
    left, value_and_tail = text.split("「", 1)
    _, tail = value_and_tail.split("」", 1)
    return left + "〔条款值〕" + tail


def decide(case, documents, events, semantic, method, expected_heads=None):
    if case.selected is None:
        return "clarify"
    proofs = defaultdict(set)
    incomplete = set()
    observed_heads = lifecycle_heads(events) if expected_heads is not None else {}
    for doc in documents:
        if case.selected not in doc.body or case.version not in doc.body:
            continue
        fields = [field for field in case.fields if field in doc.body]
        if len(fields) != 1:
            continue
        field = fields[0]
        if expected_heads is not None and observed_heads.get(doc.key) != expected_heads.get(doc.key):
            incomplete.add(field)
            continue
        if method in ("clause_only", "proof_and_clause") and not semantic[normalized_clause(doc)]:
            continue
        if method != "clause_only" and not authority(events, doc, method):
            continue
        value = doc.body.split("「", 1)[1].split("」", 1)[0]
        proofs[field].add(value)
    sufficient = not incomplete and all(len(proofs[field]) == 1 for field in case.fields)
    return "skip" if sufficient else "retrieve"


def lifecycle_heads(events):
    heads = {}
    for row in events:
        if row.origin != REGISTRY or row.at > AS_OF:
            continue
        latest, records = heads.get(row.document_key, (-1, set()))
        state = (row.status, row.kind, row.body_sha256)
        if row.at > latest:
            heads[row.document_key] = (row.at, {state})
        elif row.at == latest:
            records.add(state)
    return heads


def missing_event_controls(samples):
    result = {name: defaultdict(Counter) for name in ("no_snapshot_head", "require_snapshot_head")}
    for case in samples:
        expected_heads = lifecycle_heads(case.events)
        if decide(case, case.documents, case.events, None, "proof", expected_heads) != case.gold:
            raise ValueError("Complete snapshot control disagrees with the reference action")
        emitted = set()
        for index, row in enumerate(case.events):
            if row.origin != REGISTRY or row.at > AS_OF or not row.document_key.endswith("-b"):
                continue
            remaining = case.events[:index] + case.events[index + 1:]
            signature = frozenset(Counter(remaining).items())
            if signature in emitted:
                continue
            emitted.add(signature)
            for name, heads in (("no_snapshot_head", None), ("require_snapshot_head", expected_heads)):
                prediction = decide(case, case.documents, remaining, None, "proof", heads)
                result[name][case.variant].update(
                    perturbations=1, action_correct=prediction == case.gold, incorrect_skip=prediction == "skip" and case.gold != "skip",
                    preserved_correct_skip=prediction == case.gold == "skip", reference_skip=case.gold == "skip",
                    unnecessary_retrieval=prediction == "retrieve" and case.gold == "skip",
                )
    report = {}
    for name, slices in result.items():
        totals = Counter()
        for metrics in slices.values():
            totals.update(metrics)
        report[name] = {"totals": totals, "by_variant": dict(slices)}
    if report["require_snapshot_head"]["totals"]["incorrect_skip"]:
        raise ValueError("Snapshot mismatch permitted direct handling on a lost-event fixture")
    return report


def fit_scopes(encode, documents):
    original = authority_labels(panel("train", TRAIN_FRAMES))
    paired = {(prefix + suffix).format("〔条款值〕"): retained
              for prefix, positive, negative in TRAIN_PAIRED_FRAMES for suffix, retained in ((positive, True), (negative, False))}
    training = original | paired
    wordings = sorted({normalized_clause(doc) for doc in documents})

    def keys(texts):
        return {normalized_state([{"role": "user", "content": text}]) for text in texts}

    if keys(wordings) & keys(training):
        raise ValueError("Synthetic document wording overlaps earlier training")
    train = encode([(text, None) for text in training]).astype(np.float64)
    model = fit_relevance_scores(train, np.asarray(list(training.values())))
    start = perf_counter()
    result = model(encode([(text, None) for text in wordings]).astype(np.float64))
    return dict(zip(wordings, result >= 0, strict=True)), digest(training), (perf_counter() - start) * 1000


def grouped(samples, tokenizer):
    by_family = defaultdict(list)
    for case in samples:
        by_family[case.family].append(case)
    result = {}
    maximum = 0
    for size in (2, 4, 8):
        cohorts = []
        for index in range(12):
            rng = random.Random(digest(("rule-lifecycle", size, index)))
            members = [rng.choice(by_family[family]) for family in rng.sample(sorted(by_family), size)]
            documents = [doc for case in members for doc in case.documents]
            events = [row for case in members for row in case.events]
            rng.shuffle(documents)
            rng.shuffle(events)
            tasks = [case.task for case in members]
            current = request_text(tasks, [])
            structural(tokenizer, current, tasks)
            state = [{"role": "user", "content": "\n".join(doc.body for doc in documents)}, {"role": "user", "content": current}]
            maximum = max(maximum, len(tokenizer(serialize_state(state), add_special_tokens=False)["input_ids"]))
            cohorts.append((members, documents, events))
        result[size] = cohorts
    return result, maximum


def evaluate(requests, semantic, method):
    totals = Counter()
    by_variant = defaultdict(Counter)
    for members, documents, events in requests:
        predictions = [decide(case, documents, events, semantic, method) for case in members]
        replay = [decide(case, documents[::-1], events[::-1], semantic, method) for case in members]
        if predictions != replay:
            raise ValueError("Lifecycle decisions changed with presentation order")
        totals.update(requests=1, tasks=len(members), fully_correct=predictions == [case.gold for case in members])
        for case, prediction in zip(members, predictions, strict=True):
            metrics = {"tasks": 1, "action_correct": prediction == case.gold,
                       "incorrect_skip": prediction == "skip" and case.gold != "skip",
                       "unnecessary_retrieval": prediction == "retrieve" and case.gold != "retrieve"}
            by_variant[case.variant].update(metrics)
            totals.update({key: value for key, value in metrics.items() if key != "tasks"})
    return {"totals": totals, "by_variant": dict(by_variant)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    samples = list(cases())
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    mixed, maximum = grouped(samples, tokenizer)
    if maximum > 4096:
        raise ValueError("Grouped tasks exceed the structural context limit")
    start = perf_counter()
    model, language_tokenizer, sha, limit = load_cached_model(args.model, args.device)
    load_ms = (perf_counter() - start) * 1000
    cache = {}

    def encode(inputs):
        return encoded(model, language_tokenizer, inputs, cache, args.device, limit)

    start = perf_counter()
    encode([("冷态条款校对。", None)])
    first_ms = (perf_counter() - start) * 1000
    documents = [doc for case in samples for doc in case.documents]
    semantic, training, warm_ms = fit_scopes(encode, documents)
    cohorts = {"single": [([case], case.documents, case.events) for case in samples], **mixed}
    results = {method: {name: evaluate(requests, semantic, method) for name, requests in cohorts.items()} for method in METHODS}
    for result in results["proof"].values():
        totals = result["totals"]
        if totals["fully_correct"] != totals["requests"]:
            raise ValueError("Verified-source fixture failed its declared reference actions")
    report = {
        "scope": "synthetic offline; supplied record time, origin, content binding, record type, object, and required fields",
        "encoder_sha256": sha, "device": str(next(model.parameters()).device), "precision": "fp32",
        "fit_device": "cpu", "fit_precision": "fp64", "training_sha256": training,
        "panel_sha256": digest([asdict(case) for case in samples]), "as_of": AS_OF,
        "single_requests": len(samples), "grouped_max_text_tokens_excluding_structured_events": maximum,
        "timing": {"cold_encoder_load_ms": round(load_ms, 2), "cold_first_encode_ms": round(first_ms, 2),
                   "warm_semantic_baseline_all_clauses_ms": round(warm_ms, 2), "warm_unique_clauses": len(semantic)},
        "results": results, "missing_event_controls": missing_event_controls(samples),
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
