"""Build and audit a new request-only synthetic candidate development panel."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from audit_candidate_near_duplicates import shingles
from enterprise_router.candidate_data import audit_requests, normalized_state
from enterprise_router.candidate_dataset import file_hash, read_jsonl, request, write_json, write_jsonl
from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.candidate_pool_isolation import LEGACY_REQUESTS, audit_rows
from enterprise_router.pilot_verifiers import verify_output


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "candidate-target-development-v1"
POOL = ROOT / "data/candidate-router-v1"
QUOTAS = {
    "train": {"enterprise_zh": 96, "verifiable": 60, "multi_turn": 48, "long_or_boundary": 36},
    "validation": {"enterprise_zh": 24, "verifiable": 15, "multi_turn": 12, "long_or_boundary": 9},
}


@dataclass(frozen=True)
class Scenario:
    name: str
    operation: str
    target: str
    other: str
    context: str
    language: str = "zh"


FAMILIES = {
    ("train", "enterprise_zh", 12): (
        Scenario("lamp-inspection", "sum", "通过复验", "等候复验", "设施组要从灯具验收表核算今天可以入库的件数。"),
        Scenario("room-handover", "list", "允许移交", "缺钥匙", "行政安排会议室移交，需把可移交房间的档号填进清单。"),
        Scenario("bindery-replenishment", "top", "需补料", "储量充足", "印装车间只能先处理一个补料工位，以缺件数确定先后。"),
        Scenario("museum-caption", "one", "采用稿", "备选稿", "展签审阅已确定采用稿，制版单只能填写最终稿号。"),
        Scenario("library-receipts", "count", "已核对", "待复核", "馆务要报告已核对的签收单份数。表中数量列是箱数。"),
        Scenario("garden-water", "spread", "西侧实测", "东侧示意", "养护组用实测用水量的极差检查同区支路是否均匀。"),
        Scenario("training-room", "sum", "第二场锁定", "第一场结清", "排班员要确认第二场培训还应扣留的座位总数。"),
        Scenario("costume-desk", "list", "需回收", "已退回", "演出结束后登记尚需回收的道具柜编号。"),
    ),
    ("validation", "enterprise_zh", 12): (
        Scenario("hinge-batch", "top", "返修优先", "已复位", "备件库的工单只留一个待返修批次。缺陷数量最多者先处理。"),
        Scenario("market-freezer", "spread", "温区合格", "脱离监测", "市集筹备组比较有效采样点标示值的最高和最低差距。"),
    ),
    ("train", "verifiable", 12): (
        Scenario("ticket-extract", "one", "生效票联", "重复票联", "从票联快照抽取唯一生效记录的编号，用于导入程序。"),
        Scenario("counter-parse", "count", "浮标组", "陆标组", "统计数据文件中浮标记录的行数，每个编号出现一次。"),
        Scenario("score-range", "spread", "计分", "演示", "队赛计分核查需要计算有效分数的极差。"),
        Scenario("sort-worklist", "list", "ready", "waiting", "Queue only the items that are ready. Record the identifiers for the importer.", "en"),
        Scenario("energy-meter", "sum", "采样有效", "校对中", "把有资格参与统计的计量记录相加。数量用相同整数单位。"),
    ),
    ("validation", "verifiable", 5): (
        Scenario("seed-number-sum", "sum", "counted", "discarded", "Compute the total quantity from the counted rows in this seed inventory.", "en"),
        Scenario("shuttle-manifest", "count", "候补上车", "自行离场", "核对名单中候补乘客有多少人，每条名单代表一人，数量列是携带件数。"),
        Scenario("calibration-score", "top", "eligible", "excluded", "Select the eligible calibration entry with the highest score.", "en"),
    ),
    ("train", "multi_turn", 12): (
        Scenario("festival-shift", "sum", "晚场候勤", "午场候勤", "巡场人员换班，交接表分两时段。"),
        Scenario("foam-material", "list", "回库清理", "装车检查", "包装班正在更新泡棉清单，先确认要查哪一步。"),
        Scenario("booking-version", "one", "三版锁定", "二版锁定", "预约快照里有两版可区分的登记。"),
        Scenario("donation-bundle", "clarify", "站点留用", "外借展陈", "登记员只需要一类物资的合计，目前两类都可能是目标。"),
    ),
    ("validation", "multi_turn", 6): (
        Scenario("studio-recap", "count", "签名补齐", "签名待确认", "工作室原想统计缺签工单，交接时会修订对象。"),
        Scenario("parcel-counter", "clarify", "场馆自取", "统一配送", "发放点两组都存放包裹，交接信息没说先汇报哪一组。"),
    ),
    ("train", "long_or_boundary", 12): (
        Scenario("bin-register", "list", "本旬复核", "本旬已销", "库位总表保留了以前各旬的记录，只需要本旬仍需复核的档号。"),
        Scenario("anchor-drift", "spread", "当轮确认", "当轮待签", "汇编中包含旧轮测点，审核只接受本轮确认的测量值。"),
        Scenario("page-credits", "sum", "本版增配", "本版取消", "配额流水保留多版历史，只有本版增配行计入新配额总量。"),
    ),
    ("validation", "long_or_boundary", 9): (
        Scenario("requisition-ledger", "sum", "今批可调", "今批冻结", "调剂台账连同旧批一并导出。仓管要计算今批状态确认为可调的件数。"),
    ),
}

INSTRUCTIONS = {
    "zh": {
        "sum": "求数量之和，返回只含整数 value 的 JSON 对象。",
        "count": "数有多少条记录，返回只含整数 value 的 JSON 对象。",
        "spread": "用最大数量减去最小数量，返回只含整数 value 的 JSON 对象。",
        "top": "数量最多的记录优先，同值选档号字典序最小者。返回只含字符串 code 的 JSON 对象。",
        "list": "按档号字典序提取，返回只含字符串列表 codes 的 JSON 对象。",
        "one": "提取唯一一条的档号，返回只含字符串 code 的 JSON 对象。",
    },
    "en": {
        "sum": "Return a JSON object containing only the integer field value.",
        "top": "If tied, pick the lexicographically first identifier. Return a JSON object with the string field code and no other fields.",
        "list": "Sort the identifiers lexicographically. Return a JSON object with only the string array codes.",
    },
}


def fixture_rows(scenario, variant, *, long):
    random = Random(int(sha256(f"{SOURCE}:{scenario.name}:{variant}".encode()).hexdigest(), 16))
    target_count = 1 if scenario.operation == "one" else random.randrange(2, 8)
    categories = [scenario.target] * target_count + [scenario.other] * random.randrange(2, 7)
    current_count = len(categories)
    if long:
        categories += [scenario.target if index % 4 == 0 else f"归档分类 {index // 16 + 1}"
                       for index in range(144)]
    ids = random.sample(range(10000, 99999), len(categories))
    records = [{"code": f"{identifier:05}", "category": category, "quantity": random.randrange(1, 100)}
               for identifier, category in zip(ids, categories, strict=True)]
    if scenario.operation == "top" and variant % 3 == 0:
        records[0]["quantity"] = records[1]["quantity"] = 100
    if long:
        for index, row in enumerate(records):
            row["edition"] = "本次签发" if index < current_count else "历史抄录"
    random.shuffle(records)
    return records


def expected_answer(scenario, records):
    data = [row for row in records
            if row["category"] == scenario.target and row.get("edition", "本次签发") == "本次签发"]
    match scenario.operation:
        case "sum":
            return {"value": sum(row["quantity"] for row in data)}
        case "count":
            return {"value": len(data)}
        case "spread":
            quantities = [row["quantity"] for row in data]
            return {"value": max(quantities) - min(quantities)}
        case "top":
            return {"code": sorted(data, key=lambda row: (-row["quantity"], row["code"]))[0]["code"]}
        case "one":
            selected, = data
            return {"code": selected["code"]}
        case "list":
            return {"codes": sorted(row["code"] for row in data)}
        case "clarify":
            return {"clarify": ["category"]}
    raise ValueError(f"Unknown operation: {scenario.operation}")


def fixture_text(records):
    fields = ("code", "category", "quantity", "edition") if "edition" in records[0] else ("code", "category", "quantity")
    return "\n".join(" | ".join(str(row[field]) for field in fields) for row in records)


def render_state(scenario, category, records):
    heading = "Code | Category | Quantity" if scenario.language == "en" else "档号 | 类别 | 数量"
    if category == "long_or_boundary":
        heading += " | 版本"
    start = f"{scenario.context}\n\n{heading}\n{fixture_text(records)}"
    if category == "multi_turn":
        if scenario.operation == "clarify":
            initial = "我还没确定要查哪一类。"
            followup = ("先汇总我指定的那一类，类别不明时请你问我。请返回只含字符串列表 clarify 的 JSON 对象，"
                        "类别字段名用 category。")
        else:
            initial = f"先按“{scenario.other}”准备。"
            followup = f"口径更正，前面那类作废，只取“{scenario.target}”。{INSTRUCTIONS['zh'][scenario.operation]}"
        return [{"role": "user", "content": f"{start}\n\n{initial}"},
                {"role": "assistant", "content": "我已记下表和当前口径，先不汇总。"},
                {"role": "user", "content": followup}]
    selection = (f"Use only category '{scenario.target}'." if scenario.language == "en"
                 else f"只纳入类别为“{scenario.target}”的行。")
    if category == "long_or_boundary":
        selection += "只读本次签发版，历史抄录中的同类记录也要排除。"
    return [{"role": "user", "content": f"{start}\n\n{selection}{INSTRUCTIONS[scenario.language][scenario.operation]}"}]


def build_records():
    content = {"requests/train.jsonl": [], "requests/validation.jsonl": [], "fixtures.jsonl": [],
               "verifiers.jsonl": [], "rubrics.jsonl": [], "answerability.jsonl": []}
    for (split, category, count), scenarios in sorted(FAMILIES.items()):
        for scenario in scenarios:
            family = f"{SOURCE}:{scenario.name}"
            for variant in range(1, count + 1):
                key = f"{scenario.name}:{variant:02d}"
                records = fixture_rows(scenario, variant, long=category == "long_or_boundary")
                row = request(SOURCE, key, family, render_state(scenario, category, records), scenario.language,
                              scenario.operation, split=split, document_id=family, conversation_id=f"{SOURCE}:{key}")
                rid = row["request_id"]
                expected = expected_answer(scenario, records)
                content[f"requests/{split}.jsonl"].append(row)
                content["fixtures.jsonl"].append({"fixture_id": f"{rid}:fixture", "request_id": rid,
                                                 "provenance": "ai_synthetic", "visible": True, "content": {"rows": records}})
                content["verifiers.jsonl"].append({"verifier_id": f"{rid}:verifier", "request_id": rid,
                                                  "kind": "strict_json_exact_v1", "expected": expected})
                content["rubrics.jsonl"].append({"rubric_id": f"{rid}:rubric", "request_id": rid, "expected": expected,
                                                "critical_failures": ["wrong_answer", "extra_fields", "invalid_json", "truncation"],
                                                "scoring": "binary_exact"})
                content["answerability.jsonl"].append({
                    "request_id": rid, "quota_category": category, "provenance": "ai_synthetic",
                    "answerability": "clarification_expected" if scenario.operation == "clarify" else "fixture_backed",
                    "required_evidence_ids": [f"{rid}:fixture"], "required_tool_fixture_ids": [],
                    "verifier_id": f"{rid}:verifier", "rubric_id": f"{rid}:rubric",
                })
    return content


def near_duplicates(first, second):
    left, right = [list(map(shingles, rows)) for rows in (first, second)]
    threshold = .80
    matches = 0
    for terms in left:
        for reference in right:
            if not reference or min(len(terms), len(reference)) < threshold * max(len(terms), len(reference)):
                continue
            overlap = len(terms & reference)
            matches += overlap >= threshold * (len(terms) + len(reference) - overlap)
    return matches


def audit(content):
    train, validation = (content[f"requests/{split}.jsonl"] for split in QUOTAS)
    requests = train + validation
    summary = audit_requests(requests)
    if summary["screening"]["finding_count"] or len({normalized_state(row["state"]) for row in requests}) != len(requests):
        raise ValueError("Duplicate conversation or screening finding")
    quotas = {split: Counter() for split in QUOTAS}
    lengths = {category: [] for category in QUOTAS["train"]}
    for row, fixture, rubric, verifier, answerability in zip(
        requests, content["fixtures.jsonl"], content["rubrics.jsonl"],
        content["verifiers.jsonl"], content["answerability.jsonl"], strict=True,
    ):
        rid = row["request_id"]
        if any(item["request_id"] != rid for item in (fixture, rubric, verifier, answerability)):
            raise ValueError(f"Sidecar mismatch for {rid}")
        expected = verifier["expected"]
        if (expected != rubric["expected"] or verify_output(json.dumps(expected), verifier)["status"] != "pass"
                or verify_output(json.dumps({**expected, "extra": 1}), verifier)["status"] != "fail"
                or verify_output(json.dumps(expected), verifier, truncated=True)["status"] != "fail"
                or fixture_text(fixture["content"]["rows"]) not in row["state"][0]["content"]
                or answerability["required_evidence_ids"] != [fixture["fixture_id"]]
                or answerability["rubric_id"] != rubric["rubric_id"]
                or answerability["verifier_id"] != verifier["verifier_id"]):
            raise ValueError(f"Fixture or verifier contract failed for {rid}")
        quotas[row["split"]][answerability["quota_category"]] += 1
        lengths[answerability["quota_category"]].append(sum(len(turn["content"]) for turn in row["state"]))
    if quotas != QUOTAS:
        raise ValueError(f"Development quotas differ: {quotas}")

    old_paths = [POOL / name for name in (*LEGACY_REQUESTS, "requests/train.jsonl", "requests/validation.jsonl")]
    old_data = {path.relative_to(POOL).as_posix(): read_jsonl(path) for path in old_paths}
    old_summary, _ = audit_rows(requests, old_data)
    within = near_duplicates(train, validation)
    legacy = near_duplicates(requests, [row for rows in old_data.values() for row in rows])
    if within or legacy or old_summary["decision_counts"].get("excluded_known_overlap", 0):
        raise ValueError(f"Cross-split or old-panel overlap: {within=}, {legacy=}, {old_summary['decision_counts']}")

    catalog_path = POOL / "catalog-local-v1.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    matrix = inspect_matrix(requests, [], content["verifiers.jsonl"], catalog["execution_policy"])
    if not matrix["matches_frozen_pilot_size"] or matrix["missing_verifier_requests"]:
        raise ValueError("Draft catalog matrix does not match the panel")
    return {**summary, "scope": "synthetic development request and strict-answer preparation",
            "catalog_sha256": file_hash(catalog_path), "quota_counts": quotas,
            "families_by_split": {split: len({row["family_id"] for row in requests if row["split"] == split})
                                  for split in QUOTAS},
            "characters_by_quota": {name: {"min": min(values), "max": max(values)} for name, values in lengths.items()},
            "answerability_counts": Counter(row["answerability"] for row in content["answerability.jsonl"]),
            "language_counts": Counter(row["language"] for row in requests),
            "fixtures": len(content["fixtures.jsonl"]), "reference_checks_passed": len(requests),
            "languages_by_split": {split: Counter(row["language"] for row in requests if row["split"] == split)
                                   for split in QUOTAS},
            "overlap": {"old_development_rows": old_summary["legacy_request_count"], "exact_or_normalized_matches": 0,
                        "cross_split_jaccard_flags": within, "old_development_jaccard_flags": legacy,
                        "shingle_width": 5, "threshold": .80,
                        "old_input_sha256": {path.relative_to(POOL).as_posix(): file_hash(path) for path in old_paths}},
            "execution_ready": False, "training_ready": False, "matrix": matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new panel directory")
    content = build_records()
    result = audit(content)
    (args.output / "requests").mkdir(parents=True)
    for name, rows in content.items():
        write_jsonl(args.output / name, rows)
    bindings = (Path(__file__), ROOT / "scripts/audit_candidate_near_duplicates.py",
                *(ROOT / f"src/enterprise_router/{name}.py" for name in (
                    "candidate_data", "candidate_dataset", "candidate_matrix", "candidate_pool_isolation", "pilot_verifiers")),
                *(ROOT / f"schemas/candidate-router/{name}.schema.json" for name in (
                    "request", "fixture", "rubric", "verifier")))
    result["contract_sha256"] = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in bindings}
    result["file_sha256"] = {name: file_hash(args.output / name) for name in content}
    write_json(args.output / "manifest.json", result)


if __name__ == "__main__":
    main()
