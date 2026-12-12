"""Frozen AI-synthetic seed; generated without reading any existing partitions."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path

from .pilot_verifiers import verify_output

VERSION = "pilot-seed-v1"
LANES = ("self_contained", "fixture_backed", "clarification_expected")
FAMILIES = (
    ("sum", "self_contained"), ("difference", "self_contained"),
    ("product", "self_contained"), ("maximum", "self_contained"),
    ("sort", "self_contained"),
    ("stock_total", "fixture_backed"), ("threshold", "fixture_backed"),
    ("lookup", "fixture_backed"), ("count_active", "fixture_backed"),
    ("minimum_price", "fixture_backed"),
    ("missing_currency", "clarification_expected"),
    ("missing_target", "clarification_expected"),
    ("missing_dates", "clarification_expected"),
    ("missing_unit", "clarification_expected"),
    ("missing_recipient", "clarification_expected"),
)
VALIDATION_FAMILIES = {"sort", "minimum_price", "missing_recipient"}
SCHEMA_FILES = ("pilot-request.schema.json", "fixture.schema.json", "rubric.schema.json",
                "verifier.schema.json", "pilot-manifest.schema.json")
DATA_FILES = ("requests/train.jsonl", "requests/validation.jsonl", "fixtures.jsonl", "rubrics.jsonl", "verifiers.jsonl")
SCHEMA_DIRECTORY = Path(__file__).resolve().parents[2] / "schemas" / "candidate-router"


def _load_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def reject(value):
        raise ValueError("nonfinite JSON")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject)


def _check_schema(value, schema):
    """Validate the bounded keyword subset used by the five frozen schemas."""
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}
    if kind is not None and type(value) is not types[kind]:
        raise ValueError("schema type mismatch")
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        raise ValueError("schema constant mismatch")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("schema enum mismatch")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or ("pattern" in schema and re.search(schema["pattern"], value) is None):
            raise ValueError("schema string mismatch")
    if type(value) is int and value < schema.get("minimum", value):
        raise ValueError("schema integer mismatch")
    if isinstance(value, dict):
        if not set(schema.get("required", ())) <= value.keys():
            raise ValueError("schema missing property")
        if not schema.get("minProperties", 0) <= len(value) <= schema.get("maxProperties", len(value)):
            raise ValueError("schema property count")
        properties, additional = schema.get("properties", {}), schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in properties:
                _check_schema(item, properties[key])
            elif additional is False:
                raise ValueError("schema unexpected property")
            elif isinstance(additional, dict):
                _check_schema(item, additional)
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ValueError("schema array count")
        if schema.get("uniqueItems") and len({_json(item) for item in value}) != len(value):
            raise ValueError("schema duplicate array item")
        for item in value:
            _check_schema(item, schema.get("items", {}))


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _task(family, variant):
    n = variant + 2
    fixture = None
    if family == "sum":
        question, answer = f"计算 {n}+{n + 7}。", {"result": 2 * n + 7}
    elif family == "difference":
        question, answer = f"计算 {n + 20}-{n}。", {"result": 20}
    elif family == "product":
        question, answer = f"计算 {n}×{n + 3}。", {"result": n * (n + 3)}
    elif family == "maximum":
        question, answer = f"求 [{n}, {n + 8}, {n + 2}] 的最大值。", {"result": n + 8}
    elif family == "sort":
        question, answer = f"将 [{n + 4}, {n}, {n + 1}] 升序排序。", {"result": [n, n + 1, n + 4]}
    elif family == "stock_total":
        fixture = {"stocks": [n, n + 4, n + 8]}
        question, answer = "求 fixture 中 stocks 的总数。", {"result": 3 * n + 12}
    elif family == "threshold":
        fixture = {"value": n, "threshold": 4, "rule": "value >= threshold 时 status 为 alert，否则为 normal"}
        question, answer = "根据 fixture 规则返回 status。", {"status": "alert" if n >= 4 else "normal"}
    elif family == "lookup":
        fixture = {"directory": {"alpha": f"team-{n}", "beta": f"team-{n + 1}"}, "key": "beta"}
        question, answer = "返回 directory 中 key 对应的 owner。", {"owner": f"team-{n + 1}"}
    elif family == "count_active":
        fixture = {"records": [{"active": True}, {"active": variant % 2 == 0}, {"active": False}]}
        question, answer = "统计 fixture 中 active 为 true 的记录数量。", {"result": 2 if variant % 2 == 0 else 1}
    elif family == "minimum_price":
        fixture = {"prices": {f"item-{n}": n + 8, f"item-{n + 1}": n + 1, f"item-{n + 2}": n + 4}}
        question, answer = "返回 fixture 中最低价格对应的 item。", {"item": f"item-{n + 1}"}
    else:
        missing = {"missing_currency": ["currency"], "missing_target": ["target"],
                   "missing_dates": ["start_date", "end_date"], "missing_unit": ["unit"],
                   "missing_recipient": ["recipient"]}[family]
        questions = {
            "missing_currency": f"请将金额 {n * 100} 按指定币种展示；币种没有提供。",
            "missing_target": f"请为任务 {n} 执行重启；目标资源没有提供。",
            "missing_dates": f"请汇总项目 {n} 指定日期区间的数据；起止日期都没有提供。",
            "missing_unit": f"请换算长度 {n * 10}；原始单位没有提供。",
            "missing_recipient": f"请把报告 {n} 发送给指定收件人；收件人没有提供。",
        }
        question, answer = questions[family], {"action": "clarify", "missing_fields": missing}
    types = {k: ("integer array" if isinstance(v, list) and v and type(v[0]) is int else
                 "string array" if isinstance(v, list) else "integer" if type(v) is int else "string")
             for k, v in answer.items()}
    question += " 只输出一个严格 JSON 对象，不得附加解释或额外字段。字段类型：" + _json(types) + "。"
    if family.startswith("missing_"):
        question += ("缺少必需信息时 action 使用 clarify；missing_fields 用规范字段名，"
                     "币种 currency，目标资源 target，起始日期 start_date，结束日期 end_date，"
                     "原始单位 unit，收件人 recipient；多个字段按上述顺序排列。")
    if fixture is not None:
        question += " 可见 fixture（AI 合成，ai_synthetic，不代表真实企业事实）：" + _json(fixture)
    return question, answer, fixture


def build_seed():
    requests, fixtures, rubrics, verifiers = [], [], [], []
    for family, lane in FAMILIES:
        split = "validation" if family in VALIDATION_FAMILIES else "train"
        for variant in range(4):
            rid = f"{VERSION}-{family}-{variant + 1:02d}"
            question, expected, fixture = _task(family, variant)
            fixture_ids = [rid + "-fixture"] if fixture is not None else []
            requests.append({"request_id": rid, "family_id": family, "conversation_id": rid,
                             "split": split, "lane": lane, "provenance": "ai_synthetic",
                             "state": [{"role": "user", "content": question}],
                             "fixture_ids": fixture_ids, "rubric_id": rid + "-rubric",
                             "verifier_id": rid + "-verifier"})
            if fixture is not None:
                fixtures.append({"fixture_id": fixture_ids[0], "request_id": rid,
                                 "provenance": "ai_synthetic", "visible": True, "content": fixture})
            rubrics.append({"rubric_id": rid + "-rubric", "request_id": rid,
                            "expected": expected, "critical_failures": ["wrong_answer", "extra_fields",
                            "invalid_json", "refusal", "truncation"], "scoring": "binary_exact"})
            verifiers.append({"verifier_id": rid + "-verifier", "request_id": rid,
                              "kind": "strict_json_exact_v1", "expected": expected})
    validate_seed(requests, fixtures, rubrics, verifiers)
    return requests, fixtures, rubrics, verifiers


def validate_seed(requests, fixtures, rubrics, verifiers):
    if len(requests) != 60 or Counter(r["split"] for r in requests) != {"train": 48, "validation": 12}:
        raise ValueError("incorrect partition size")
    families = {}
    fixture_map = {f["fixture_id"]: f for f in fixtures}
    rubric_map = {r["rubric_id"]: r for r in rubrics}
    verifier_map = {v["verifier_id"]: v for v in verifiers}
    if (len({r["request_id"] for r in requests}) != 60 or len(rubric_map) != 60 or len(verifier_map) != 60
            or len(rubrics) != 60 or len(verifiers) != 60):
        raise ValueError("duplicate or missing identifiers")
    if len(fixture_map) != len(fixtures) or len(fixtures) != 20:
        raise ValueError("duplicate or missing fixtures")
    conversations = {}
    for row in requests:
        families.setdefault(row["family_id"], set()).add(row["split"])
        conversations.setdefault(row["conversation_id"], set()).add(row["split"])
        if row["split"] not in ("train", "validation") or row["lane"] not in LANES:
            raise ValueError("forbidden partition or lane")
        if row["provenance"] != "ai_synthetic" or not row["request_id"].startswith(VERSION + "-"):
            raise ValueError("invalid request provenance or namespace")
        if set(row) != {"request_id", "family_id", "conversation_id", "split", "lane", "provenance", "state", "fixture_ids", "rubric_id", "verifier_id"}:
            raise ValueError("unexpected request fields")
        rubric, verifier = rubric_map[row["rubric_id"]], verifier_map[row["verifier_id"]]
        if rubric["request_id"] != row["request_id"] or verifier["request_id"] != row["request_id"]:
            raise ValueError("sidecar request mismatch")
        if rubric["expected"] != verifier["expected"] or verify_output(_json(rubric["expected"]), verifier)["status"] != "pass":
            raise ValueError("invalid reference answer")
        if _json(rubric["expected"]) in row["state"][0]["content"]:
            raise ValueError("reference answer leaked into rendered request")
        if row["lane"] == "fixture_backed" and not row["fixture_ids"]:
            raise ValueError("missing fixture")
        for fid in row["fixture_ids"]:
            fixture = fixture_map[fid]
            if fixture["request_id"] != row["request_id"] or fixture["provenance"] != "ai_synthetic" or fixture["visible"] is not True:
                raise ValueError("invalid fixture")
            if _json(fixture["content"]) not in row["state"][0]["content"]:
                raise ValueError("fixture not rendered")
    if len(families) != 15 or any(len(splits) != 1 for splits in families.values()):
        raise ValueError("family leakage")
    if any(len(splits) != 1 for splits in conversations.values()):
        raise ValueError("conversation leakage")
    if len(conversations) != 60:
        raise ValueError("conversation identifiers must be unique in this seed")
    if any(count != 4 for count in Counter(r["family_id"] for r in requests).values()):
        raise ValueError("incomplete family")
    if {r["lane"] for r in requests if r["split"] == "validation"} != set(LANES):
        raise ValueError("missing validation lane")
    return True


def prepare_frozen_seed(output_directory, schema_directory=SCHEMA_DIRECTORY):
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; frozen seed cannot be overwritten")
    rows, fixtures, rubrics, verifiers = build_seed()
    output.mkdir(parents=True, exist_ok=True)
    content = {"requests/train.jsonl": [r for r in rows if r["split"] == "train"],
               "requests/validation.jsonl": [r for r in rows if r["split"] == "validation"],
               "fixtures.jsonl": fixtures, "rubrics.jsonl": rubrics, "verifiers.jsonl": verifiers}
    for name, records in content.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(_json(r) + "\n" for r in records), encoding="utf-8")
    manifest = {"schema_version": VERSION, "provenance": "ai_synthetic", "request_count": 60,
                "family_count": 15, "partition_counts": dict(Counter(r["split"] for r in rows)),
                "family_counts": dict(sorted(Counter(r["family_id"] for r in rows).items())),
                "lane_counts": dict(Counter(r["lane"] for r in rows)),
                "partition_lane_counts": {s: dict(Counter(r["lane"] for r in rows if r["split"] == s)) for s in ("train", "validation")},
                "files": {name: sha256(output / name) for name in sorted(content)},
                "schemas": {name: {"path": "schemas/candidate-router/" + name,
                                     "sha256": sha256(Path(schema_directory) / name), "schema_version": VERSION}
                            for name in SCHEMA_FILES},
                "protocol_source_sha256": sha256(__file__),
                "verifier_source_sha256": sha256(Path(__file__).with_name("pilot_verifiers.py")),
                "data_ready": True, "execution_ready": False, "training_ready": False,
                "outcome_count": 0, "input_max_tokens_recommended": 1024,
                "seed_max_new_tokens_recommended": 128, "standard_max_new_tokens_recommended": 256,
                "remaining_gates": ["candidate_revision_and_budget_freeze", "execution_preflight", "real_candidate_outcomes"],
                "scope": "deterministic_seed_only_not_business_acceptance_or_independent_test",
                "input_policy": "generated_in_memory_no_existing_partition_reads"}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    audit_frozen_seed(output, schema_directory)
    return manifest


def audit_frozen_seed(directory, schema_directory=SCHEMA_DIRECTORY):
    """Reject artifact, source, schema, partition and reference drift before execution."""
    root, schema_root = Path(directory), Path(schema_directory)
    actual_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual_files != set(DATA_FILES) | {"manifest.json"}:
        raise ValueError("extra or missing frozen files")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("frozen files cannot be symlinks")
    manifest = _load_json((root / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest.get("files", {})) != set(DATA_FILES) or set(manifest.get("schemas", {})) != set(SCHEMA_FILES):
        raise ValueError("incomplete manifest bindings")
    schemas = {}
    for name in SCHEMA_FILES:
        binding = manifest["schemas"][name]
        expected = {"path": "schemas/candidate-router/" + name,
                    "sha256": sha256(schema_root / name), "schema_version": VERSION}
        if binding != expected:
            raise ValueError("schema hash or version drift")
        schemas[name] = _load_json((schema_root / name).read_text(encoding="utf-8"))
    _check_schema(manifest, schemas["pilot-manifest.schema.json"])
    if manifest["protocol_source_sha256"] != sha256(__file__) or manifest["verifier_source_sha256"] != sha256(Path(__file__).with_name("pilot_verifiers.py")):
        raise ValueError("source hash drift")
    data = {}
    for name in DATA_FILES:
        if manifest["files"][name] != sha256(root / name):
            raise ValueError("data file hash drift")
        data[name] = [_load_json(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]
        schema_name = "pilot-request.schema.json" if name.startswith("requests/") else name.replace("s.jsonl", ".schema.json")
        for row in data[name]:
            _check_schema(row, schemas[schema_name])
            if name.startswith("requests/") and row["split"] != Path(name).stem:
                raise ValueError("request partition filename mismatch")
    rows = data["requests/train.jsonl"] + data["requests/validation.jsonl"]
    validate_seed(rows, data["fixtures.jsonl"], data["rubrics.jsonl"], data["verifiers.jsonl"])
    expected_rows, expected_fixtures, expected_rubrics, expected_verifiers = build_seed()
    for actual, expected in ((rows, expected_rows), (data["fixtures.jsonl"], expected_fixtures),
                             (data["rubrics.jsonl"], expected_rubrics), (data["verifiers.jsonl"], expected_verifiers)):
        if sorted(actual, key=_json) != sorted(expected, key=_json):
            raise ValueError("frozen seed content drift")
    expected_stats = {"partition_counts": dict(Counter(r["split"] for r in rows)),
                      "family_counts": dict(Counter(r["family_id"] for r in rows)),
                      "lane_counts": dict(Counter(r["lane"] for r in rows)),
                      "partition_lane_counts": {s: dict(Counter(r["lane"] for r in rows if r["split"] == s)) for s in ("train", "validation")}}
    if any(manifest[k] != v for k, v in expected_stats.items()):
        raise ValueError("manifest statistics drift")
    return manifest
