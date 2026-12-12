"""Offline deterministic, family-isolated bridge seed with private exact answers."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json

from .pilot_verifiers import verify_output

VERSION = "bridge-seed-v1"
FAMILIES = {
    "state_arithmetic": ("stock_lookup", "single_change_balance", "quantity_price_total"),
    "constraint_selection": ("smallest_cost_comparison", "capacity_single_filter", "eligible_cost_choice"),
    "policy_resolution": ("policy_id_lookup", "active_policy_filter", "latest_eligible_policy"),
    "context_aggregation": ("record_value_lookup", "single_tag_sum", "linked_value_addition"),
    "clarification": ("missing_field_lookup", "name_match_resolution", "scoped_unit_conversion"),
}
DIFFICULTY_GRADIENT = {family: level for families in FAMILIES.values()
                       for family, level in zip(families, ("single_step", "single_condition", "two_step"))}
VALIDATION_FAMILIES = {families[-1] for families in FAMILIES.values()}
DATA_FILES = ("requests/train.jsonl", "requests/validation.jsonl", "rubrics.jsonl", "verifiers.jsonl")
SCHEMA_FILES = ("bridge-request.schema.json", "bridge-rubric.schema.json", "bridge-verifier.schema.json", "bridge-manifest.schema.json")
SCHEMA_DIRECTORY = Path(__file__).resolve().parents[2] / "schemas" / "candidate-router"
EXPANSION_GATES = {
    "run_9b": "strict_pass_25_to_53_and_at_least_6_semantic_failures_across_at_least_2_domains",
    "pause_expansion": "strict_pass_at_least_54_of_60_and_semantic_failures_at_most_3",
    "audit_difficulty_first": "strict_pass_at_most_24_of_60",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("nonfinite JSON")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_schema(value, schema):
    """Check the frozen schema keyword subset without external dependencies."""
    if "oneOf" in schema:
        successes = 0
        for alternative in schema["oneOf"]:
            try:
                _check_schema(value, alternative)
            except ValueError:
                continue
            successes += 1
        if successes != 1:
            raise ValueError("schema oneOf mismatch")
    types = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}
    if "type" in schema and type(value) is not types[schema["type"]]:
        raise ValueError("schema type mismatch")
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        raise ValueError("schema constant mismatch")
    if "enum" in schema and not any(type(value) is type(v) and value == v for v in schema["enum"]):
        raise ValueError("schema enum mismatch")
    if isinstance(value, str):
        import re
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            raise ValueError("schema string length mismatch")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            raise ValueError("schema pattern mismatch")
    if isinstance(value, dict):
        if not set(schema.get("required", ())) <= value.keys():
            raise ValueError("schema missing property")
        if not schema.get("minProperties", 0) <= len(value) <= schema.get("maxProperties", len(value)):
            raise ValueError("schema property count mismatch")
        props, extra = schema.get("properties", {}), schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                _check_schema(item, props[key])
            elif extra is False:
                raise ValueError("schema additional property")
            elif isinstance(extra, dict):
                _check_schema(item, extra)
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ValueError("schema array size mismatch")
        for item in value:
            _check_schema(item, schema.get("items", {}))


def _task(family, v):
    """Fresh predeclared bridge tasks, with no existing dataset or outcome reads."""
    n = v + 1
    ids = ["R8", "R3", "R6", "R1"]
    # Each family keeps its target at a different visible position in every variant.
    order = [(0, 2, 3, 1), (3, 1, 0, 2), (1, 3, 2, 0), (2, 0, 1, 3)][v]
    rows = [{"id": ids[i], "value": 13 + 7*i + n} for i in order]
    if family == "stock_lookup":
        data = {"bins": rows, "requested_bin": ids[v]}
        rule = "按requested_bin精确查找bins.id，返回value。"
        answer = 13 + 7*v + n
    elif family == "single_change_balance":
        data = {"opening": 23 + n*8, "change": -3*n, "posted": v%2==0}
        rule = "posted=true时将带符号change加到opening，否则保持opening，返回余额。"
        answer = data["opening"] + (data["change"] if data["posted"] else 0)
    elif family == "quantity_price_total":
        data = {"lines": [{"quantity": n+1, "unit_price": 4}, {"quantity": 3, "unit_price": n+2}]}
        rule = "每行quantity乘unit_price，再将两行费用相加，返回总费用。"
        answer = sum(r["quantity"]*r["unit_price"] for r in data["lines"])
    elif family == "smallest_cost_comparison":
        data = {"offers": [{"id": ids[i], "cost": 2+n if i==v else 20+i} for i in order]}
        rule = "返回cost唯一最小的报价id。"
        answer = ids[v]
    elif family == "capacity_single_filter":
        data = {"machines": [{"id": ids[i], "capacity": 30+n if i==v else 4+i} for i in order], "required_capacity": 20}
        rule = "恰有一台capacity不低于required_capacity，返回其id。"
        answer = ids[v]
    elif family == "eligible_cost_choice":
        decoy = (v+1)%4
        data = {"offers": [{"id": ids[i], "eligible": i!=decoy,
                            "cost": 1 if i==decoy else n+3 if i==v else 10+i} for i in order]}
        rule = "先保留eligible=true的报价，再选cost唯一最小，返回id。"
        answer = ids[v]
    elif family == "policy_id_lookup":
        data = {"policies": rows, "policy_id": ids[v]}
        rule = "精确查找policy_id对应的政策，返回value。"
        answer = 13 + 7*v + n
    elif family == "active_policy_filter":
        data = {"policies": [{"id": ids[i], "active": i==v} for i in order]}
        rule = "恰有一项active=true，返回其id。"
        answer = ids[v]
    elif family == "latest_eligible_policy":
        decoy = (v+1)%4
        data = {"policies": [{"id": ids[i], "eligible": i in {v,(v+2)%4},
                              "timestamp": 100+n if i==decoy else 40+n if i==v else 10+i} for i in order]}
        rule = "先保留eligible=true，再选timestamp唯一最大的政策，返回id。"
        answer = ids[v]
    elif family == "record_value_lookup":
        data = {"measurements": rows, "requested_id": ids[v]}
        rule = "在measurements中按requested_id查找id，返回value。"
        answer = 13 + 7*v + n
    elif family == "single_tag_sum":
        data = {"records": [{"id": ids[i], "tag": "green" if i%2 else "gray", "amount": n+2*i} for i in order]}
        rule = "将tag=green的所有amount求和，返回整数合计。"
        answer = sum(r["amount"] for r in data["records"] if r["tag"]=="green")
    elif family == "linked_value_addition":
        labels = ["orchid", "poppy", "iris", "lotus"]
        decoy = (v+1)%4
        records = [{"id": ids[i], "value": 13+7*i+n} for i in ([v,decoy] if v%2==0 else [decoy,v])]
        data = {"labels": [{"label": labels[i], "record_id": ids[v] if i==v else ids[decoy]} for i in order],
                "records": records, "requested_label": labels[v]}
        rule = "requested_label关联labels.label得到record_id；用该id查records，返回value。"
        answer = 13 + 7*v + n
    elif family == "missing_field_lookup":
        fields = ["account", "amount", "currency", "recipient"]
        data = {"required": fields, "provided": [f for i,f in enumerate(fields) if i!=v]}
        rule = "required中恰有一项未在provided出现，返回其字段名。"
        answer = fields[v]
    elif family == "name_match_resolution":
        names = ["Nora", "Owen", "Mira", "Ezra"]
        data = {"people": [{"id": ids[i], "name": names[i]} for i in order], "requested_name": names[v]}
        rule = "精确匹配requested_name，唯一匹配返回id，多项返回CLARIFY，零项返回NOT_FOUND。"
        answer = ids[v]
    elif family == "scoped_unit_conversion":
        units = ["cm", "m", "mm", "cm"]
        data = {"quantity": n+2, "field_unit": units[v] if v%2==0 else None,
                "message_unit": "m" if v%2==0 else units[v], "millimeters_per_unit": {"cm":10, "m":1000, "mm":1}}
        rule = "field_unit非null时使用它，否则使用message_unit；quantity乘对应millimeters_per_unit，返回整数毫米。"
        answer = data["quantity"]*data["millimeters_per_unit"][units[v]]
    else:
        raise ValueError("unknown family")
    question = "以下为全新AI合成桥接开发任务，规则和事实均在题内。规则："+rule+" 数据："+_json(data)
    question += ' 只输出严格JSON对象，唯一字段answer，值为整数或规则规定的短ID；不要解释、代码块或额外字段。'
    return question, {"answer": answer}

def build_seed():
    requests, rubrics, verifiers = [], [], []
    for domain, families in FAMILIES.items():
        for family in families:
            split = "validation" if family in VALIDATION_FAMILIES else "train"
            for v in range(4):
                rid = f"{VERSION}-{family}-{v+1:02d}"
                question, expected = _task(family, v)
                requests.append({"request_id": rid, "family_id": family, "conversation_id": rid, "split": split, "domain": domain, "lane": "self_contained", "provenance": "ai_synthetic", "state": [{"role": "user", "content": question}], "fixture_ids": [], "rubric_id": rid + "-rubric", "verifier_id": rid + "-verifier"})
                rubrics.append({"rubric_id": rid + "-rubric", "request_id": rid, "expected": expected, "scoring": "binary_exact"})
                verifiers.append({"verifier_id": rid + "-verifier", "request_id": rid, "kind": "strict_json_exact_v1", "expected": expected})
    validate_seed(requests, rubrics, verifiers)
    for family in (f for fs in FAMILIES.values() for f in fs):
        answers = {_json(v["expected"]) for r, v in zip(requests, verifiers) if r["family_id"] == family}
        if len(answers) < 3:
            raise ValueError("insufficient per-family answer diversity: " + family)
    return requests, rubrics, verifiers


def validate_seed(requests, rubrics, verifiers):
    if len(requests) != 60 or Counter(r["split"] for r in requests) != {"train": 40, "validation": 20}:
        raise ValueError("partition size mismatch")
    if Counter(r["family_id"] for r in requests) != {f: 4 for fs in FAMILIES.values() for f in fs}:
        raise ValueError("family completeness mismatch")
    if len({r["request_id"] for r in requests}) != 60 or len({r["conversation_id"] for r in requests}) != 60:
        raise ValueError("duplicate request or conversation")
    for key in ("family_id", "conversation_id"):
        partitions = {}
        for r in requests:
            partitions.setdefault(r[key], set()).add(r["split"])
        if any(len(s) != 1 for s in partitions.values()):
            raise ValueError("partition leakage")
    rm, vm = {r["rubric_id"]: r for r in rubrics}, {r["verifier_id"]: r for r in verifiers}
    if len(rubrics) != 60 or len(verifiers) != 60 or len(rm) != 60 or len(vm) != 60:
        raise ValueError("sidecar identifiers mismatch")
    for r in requests:
        expected_split = "validation" if r["family_id"] in VALIDATION_FAMILIES else "train"
        if r["split"] != expected_split or r["provenance"] != "ai_synthetic":
            raise ValueError("partition or provenance mismatch")
        domain = next(d for d, fs in FAMILIES.items() if r["family_id"] in fs)
        if r["domain"] != domain or r["lane"] != "self_contained" or r["fixture_ids"]:
            raise ValueError("request domain or visibility mismatch")
        if (len(r["state"]) != 1 or r["state"][0].get("role") != "user"
                or set(r["state"][0]) != {"role", "content"}):
            raise ValueError("unexpected visible request structure")
        rubric, verifier = rm[r["rubric_id"]], vm[r["verifier_id"]]
        if rubric["request_id"] != r["request_id"] or verifier["request_id"] != r["request_id"] or rubric["expected"] != verifier["expected"]:
            raise ValueError("sidecar mismatch")
        if verify_output(_json(rubric["expected"]), verifier)["status"] != "pass":
            raise ValueError("reference verification failed")
        if _json(rubric["expected"]) in r["state"][0]["content"]:
            raise ValueError("answer leakage")
    return True


def diagnose_output(output, verifier, *, truncated=False):
    """Diagnostic taxonomy only; strict pass remains the existing verifier's result."""
    strict = verify_output(output, verifier, truncated=truncated)
    if strict["status"] != "fail":
        return {**strict, "diagnostic": strict["status"]}
    if truncated:
        category = "truncation"
    else:
        try:
            actual = _load(output)
        except (ValueError, TypeError):
            category = "invalid_json"
        else:
            expected = verifier["expected"]
            category = "schema_mismatch" if (type(actual) is not dict or actual.keys() != expected.keys() or any(type(actual[k]) is not type(expected[k]) for k in expected)) else "semantic_mismatch"
    return {**strict, "diagnostic": category}


def prepare_frozen_seed(output_directory, schema_directory=SCHEMA_DIRECTORY):
    root = Path(output_directory)
    if root.exists() and any(root.iterdir()):
        raise ValueError("frozen seed cannot be overwritten")
    requests, rubrics, verifiers = build_seed()
    root.mkdir(parents=True, exist_ok=True)
    content = {"requests/train.jsonl": [r for r in requests if r["split"] == "train"], "requests/validation.jsonl": [r for r in requests if r["split"] == "validation"], "rubrics.jsonl": rubrics, "verifiers.jsonl": verifiers}
    for name, rows in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(_json(r) + "\n" for r in rows), encoding="utf-8")
    manifest = {"schema_version": VERSION, "provenance": "ai_synthetic", "request_count": 60, "family_count": 15, "partition_counts": {"train": 40, "validation": 20}, "domain_counts": dict(Counter(r["domain"] for r in requests)), "files": {name: _sha(root / name) for name in DATA_FILES}, "schemas": {name: _sha(Path(schema_directory) / name) for name in SCHEMA_FILES}, "protocol_source_sha256": _sha(__file__), "verifier_source_sha256": _sha(Path(__file__).with_name("pilot_verifiers.py")), "data_ready": True, "execution_ready": False, "training_ready": False, "outcome_count": 0, "input_max_tokens_recommended": 4096, "max_new_tokens_recommended": 128, "expansion_gates": EXPANSION_GATES, "scope": "ai_synthetic_feasibility_only", "input_policy": "generated_in_memory_no_existing_partition_reads", "difficulty_gradient": DIFFICULTY_GRADIENT}
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return audit_frozen_seed(root, schema_directory)


def audit_frozen_seed(directory, schema_directory=SCHEMA_DIRECTORY):
    root = Path(directory)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("symlinks forbidden")
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != set(DATA_FILES) | {"manifest.json"}:
        raise ValueError("extra or missing frozen files")
    manifest = _load((root / "manifest.json").read_text())
    schemas = {name: _load((Path(schema_directory) / name).read_text()) for name in SCHEMA_FILES}
    _check_schema(manifest, schemas["bridge-manifest.schema.json"])
    if manifest["schemas"] != {name: _sha(Path(schema_directory) / name) for name in SCHEMA_FILES}:
        raise ValueError("schema drift")
    if manifest["protocol_source_sha256"] != _sha(__file__) or manifest["verifier_source_sha256"] != _sha(Path(__file__).with_name("pilot_verifiers.py")):
        raise ValueError("source drift")
    if manifest["files"] != {name: _sha(root / name) for name in DATA_FILES}:
        raise ValueError("data hash drift")
    data = {}
    for name in DATA_FILES:
        data[name] = [_load(line) for line in (root / name).read_text().splitlines()]
        schema = "bridge-request.schema.json" if name.startswith("requests/") else "bridge-" + name.replace("s.jsonl", ".schema.json")
        for row in data[name]:
            _check_schema(row, schemas[schema])
            if name.startswith("requests/") and row["split"] != Path(name).stem:
                raise ValueError("partition filename mismatch")
    rows = data[DATA_FILES[0]] + data[DATA_FILES[1]]
    validate_seed(rows, data["rubrics.jsonl"], data["verifiers.jsonl"])
    expected = build_seed()
    if any(sorted(a, key=_json) != sorted(b, key=_json) for a, b in zip((rows, data["rubrics.jsonl"], data["verifiers.jsonl"]), expected)):
        raise ValueError("deterministic content drift")
    if manifest["difficulty_gradient"] != DIFFICULTY_GRADIENT or manifest["expansion_gates"] != EXPANSION_GATES or manifest["domain_counts"] != dict(Counter(r["domain"] for r in rows)):
        raise ValueError("manifest policy or statistics drift")
    return manifest
