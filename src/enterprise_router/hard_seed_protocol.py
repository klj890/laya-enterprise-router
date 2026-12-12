"""Offline deterministic, family-isolated hard seed with private exact answers."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json

from .pilot_verifiers import verify_output

VERSION = "hard-seed-v1"
FAMILIES = {
    "state_arithmetic": ("inventory_event_replay", "tiered_integer_invoice", "workflow_critical_path"),
    "constraint_selection": ("schedule_assignment", "budget_subset_selection", "capacity_route_selection"),
    "policy_resolution": ("effective_policy_resolution", "source_priority_snapshot", "explicit_supersession_chain"),
    "context_aggregation": ("ledger_filtered_aggregate", "cross_table_join_lookup", "context_event_state"),
    "clarification": ("conditional_required_fields", "ambiguous_entity_resolution", "unit_scope_precedence"),
}
VALIDATION_FAMILIES = {families[-1] for families in FAMILIES.values()}
DATA_FILES = ("requests/train.jsonl", "requests/validation.jsonl", "rubrics.jsonl", "verifiers.jsonl")
SCHEMA_FILES = ("hard-request.schema.json", "hard-rubric.schema.json", "hard-verifier.schema.json", "hard-manifest.schema.json")
SCHEMA_DIRECTORY = Path(__file__).resolve().parents[2] / "schemas" / "candidate-router"
EXPANSION_GATES = {
    "run_9b": "at_least_6_semantic_failures_across_at_least_2_domains",
    "pause_expansion": "strict_pass_at_least_57_of_60_and_semantic_failures_at_most_3",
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
    """Return visible rules/data and an independently computed unique solution."""
    n = v + 1
    if family == "inventory_event_replay":
        events = [{"id": f"e{i}", "delta": (i * 7 + n) % 19 - 8} for i in range(18)]
        cancelled = ["e3", "e11"]
        data = {"initial": 137 + n, "events": events + [events[5]], "cancelled": cancelled}
        rule = "事件按 id 去重；cancelled 中事件完全撤销，其余 delta 加到 initial。返回最终库存。"
        answer = data["initial"] + sum(e["delta"] for e in events if e["id"] not in cancelled)
    elif family == "tiered_integer_invoice":
        q = 73 + n * 11
        data = {"quantity": q, "first_30_unit_price": 13, "next_50_unit_price": 9, "remaining_unit_price": 6, "discount": 17 * n, "tax_percent": 7}
        rule = "按累进分段计费；先减 discount，再以整数算税 floor(折后金额*7/100)，最终金额为折后金额加税。"
        subtotal = min(q, 30) * 13 + min(max(q - 30, 0), 50) * 9 + max(q - 80, 0) * 6 - 17 * n
        answer = subtotal + subtotal * 7 // 100
    elif family == "workflow_critical_path":
        nodes = [{"id": "A", "duration": 4 + n, "deps": []}, {"id": "B", "duration": 9, "deps": []}, {"id": "C", "duration": 7, "deps": ["A"]}, {"id": "D", "duration": 2 * n, "deps": ["A", "B"]}, {"id": "E", "duration": 5, "deps": ["C", "D"]}, {"id": "F", "duration": 8, "deps": ["D"]}, {"id": "G", "duration": 3, "deps": ["E", "F"]}]
        rule = "无限并行资源；任务必须等所有 deps 完成才能开始，时间从0起，返回所有任务完成的最短时间。"
        data, ends = {"tasks": nodes}, {}
        for node in nodes:
            ends[node["id"]] = max((ends[d] for d in node["deps"]), default=0) + node["duration"]
        answer = max(ends.values())
    elif family == "schedule_assignment":
        costs = [[(i * 13 + j * 7 + n * (j + 3)) % 23 + 4 for j in range(4)] for i in range(4)]
        allowed = [[0, 1, 2], [0, 2, 3], [1, 2, 3], [0, 1, 3]]
        data = {"costs": costs, "allowed_worker_indexes": allowed}
        rule = "4任务分别分配4工人，每工人仅一次，且必须在allowed列表中。最小化总成本；同成本按工人索引序列字典序最小。返回4位工人索引ID，如0123。"
        options = [(sum(costs[i][p[i]] for i in range(4)), p) for p in permutations(range(4)) if all(p[i] in allowed[i] for i in range(4))]
        answer = "".join(map(str, min(options)[1]))
    elif family == "budget_subset_selection":
        items = [{"id": chr(65 + i), "cost": 7 + i * 3, "value": (i * 11 + n * 5) % 31 + 9} for i in range(8)]
        data = {"items": items, "budget": 53 + n, "max_items": 4}
        rule = "选择最多4项且总cost不超过budget，使value总和最大；平局选cost较小，再选拼接升序ID字典序较小。返回拼接ID。"
        options = [(-sum(i["value"] for i in subset), sum(i["cost"] for i in subset), "".join(i["id"] for i in subset)) for k in range(5) for subset in combinations(items, k) if sum(i["cost"] for i in subset) <= data["budget"]]
        answer = min(options)[2]
    elif family == "capacity_route_selection":
        routes = [{"id": f"R{i}", "capacity": 25 + i * 9, "latency": 90 - i * 7 + n, "cost": (i * 13) % 19 + 3} for i in range(9)]
        data = {"routes": routes, "demand": 44 + n * 6, "max_latency": 75}
        rule = "筛capacity>=demand且latency<=max_latency；选cost最小，再latency最小，再id字典序最小。无候选返回NONE。"
        eligible = [r for r in routes if r["capacity"] >= data["demand"] and r["latency"] <= 75]
        answer = min(eligible, key=lambda r: (r["cost"], r["latency"], r["id"]))["id"] if eligible else "NONE"
    elif family == "effective_policy_resolution":
        policies = [{"id": f"P{i}", "scope": "team" if i % 3 == 0 else "global", "start": i * 3, "end": i * 3 + 17, "priority": (i * 5 + n) % 7, "version": i} for i in range(10)]
        data = {"time": 22 + n, "scope": "team", "policies": policies}
        rule = "有效区间[start,end)，scope为team或global。先team优于global，再priority较大，再version较大。返回唯一胜出id。"
        eligible = [p for p in policies if p["start"] <= data["time"] < p["end"]]
        answer = max(eligible, key=lambda p: (p["scope"] == "team", p["priority"], p["version"]))["id"]
    elif family == "source_priority_snapshot":
        records = [{"id": f"S{i}", "source": ["cache", "system", "manual"][i % 3], "time": i * 4, "value": 100 + i * n} for i in range(12)]
        data = {"as_of": 31 + n, "priority": ["manual", "system", "cache"], "records": records}
        rule = "只保留time<=as_of。按priority列表越靠前越权威，同source选time最大。返回该记录value。"
        answer = min((r for r in records if r["time"] <= data["as_of"]), key=lambda r: (data["priority"].index(r["source"]), -r["time"]))["value"]
    elif family == "explicit_supersession_chain":
        records = [{"id": f"P{i}", "supersedes": f"P{i-1}" if i else None, "active": i != 6, "value": 70 + i * n} for i in range(9)]
        data = {"records": list(reversed(records)), "query_root": "P0"}
        rule = "从query_root沿supersedes反向寻找后继，inactive节点可穿过但不可选；仅链上active节点参加，选距根最远节点，返回value。列表顺序无意义。"
        chain, current = [], data["query_root"]
        while current is not None:
            record = next(r for r in records if r["id"] == current)
            if record["active"]:
                chain.append(record)
            current = next((r["id"] for r in records if r["supersedes"] == current), None)
        answer = chain[-1]["value"]
    elif family == "ledger_filtered_aggregate":
        rows = [{"id": f"L{i}", "team": "blue" if i % 3 else "red", "status": "posted" if i % 4 else "pending", "amount": (i * 17 + n) % 101 - 30, "period": i % 5} for i in range(75)]
        data = {"rows": rows, "cancelled_ids": ["L7", "L38"], "minimum_period": 2}
        rule = "仅team=blue、status=posted、period>=minimum_period且不在cancelled_ids的记录求amount合计；负数也计入。"
        answer = sum(r["amount"] for r in rows if r["team"] == "blue" and r["status"] == "posted" and r["period"] >= 2 and r["id"] not in data["cancelled_ids"])
    elif family == "cross_table_join_lookup":
        users = [{"id": f"U{i}", "team": f"T{i%5}", "active": i % 4 != 0} for i in range(35)]
        teams = [{"id": f"T{i}", "region": "east" if i % 2 else "west"} for i in range(5)]
        orders = [{"user_id": f"U{i%35}", "amount": (i * 7 + n) % 47 + 1, "paid": i % 3 != 0} for i in range(65)]
        data = {"users": users, "teams": teams, "orders": orders, "region": "east"}
        rule = "按id关联orders.user_id→users.id→users.team→teams.id；只统计paid且user.active且team.region=east的amount总和。"
        user_map, team_map = {u["id"]: u for u in users}, {t["id"]: t for t in teams}
        answer = sum(o["amount"] for o in orders if o["paid"] and user_map[o["user_id"]]["active"] and team_map[user_map[o["user_id"]]["team"]]["region"] == "east")
    elif family == "context_event_state":
        events = [{"seq": i, "entity": "target" if i % 3 else "other", "op": "set" if i % 7 == 0 else "add", "value": (i * 5 + n) % 23 - 6} for i in range(55)]
        data = {"initial": 20, "events": list(reversed(events)), "retracted_seq": [7, 31], "as_of": 49 + n}
        rule = "只处理target、seq<=as_of且未撤回的事件，按seq升序；set替换当前值，add累加。返回最终值。"
        answer = 20
        for e in events:
            if e["entity"] == "target" and e["seq"] <= data["as_of"] and e["seq"] not in data["retracted_seq"]:
                answer = e["value"] if e["op"] == "set" else answer + e["value"]
    elif family == "conditional_required_fields":
        modes = ["wire", "card", "wire", "card"]
        present = [{"amount": 20, "currency": "CNY", "account": "A"}, {"amount": 30, "currency": "CNY"}, {"amount": 40, "account": "A"}, {"amount": 50, "currency": "CNY", "token": "X"}][v]
        data = {"mode": modes[v], "provided": present, "requirements": {"wire": ["amount", "currency", "account", "bank"], "card": ["amount", "currency", "token"]}}
        rule = "按mode对应requirements判必需字段；provided存在即已提供。缺失时返回按字段名字典序最小的缺失字段；无缺失返回READY。"
        missing = sorted(set(data["requirements"][data["mode"]]) - present.keys())
        answer = missing[0] if missing else "READY"
    elif family == "ambiguous_entity_resolution":
        entities = [{"id": f"E{i}", "name": "Alex" if i % 2 else "Sam", "region": "east" if i % 3 else "west", "role": "admin" if i % 4 else "viewer"} for i in range(12)]
        query = [{"name": "Alex"}, {"name": "Sam", "region": "west", "role": "viewer"}, {"name": "Alex", "region": "west"}, {"name": "Nobody"}][v]
        data = {"entities": entities, "query": query}
        rule = "按query全部精确字段匹配；唯一返回实体id；多匹配返回CLARIFY；零匹配返回NOT_FOUND，禁止猜测。"
        matches = [e for e in entities if all(e[k] == val for k, val in query.items())]
        answer = matches[0]["id"] if len(matches) == 1 else "CLARIFY" if matches else "NOT_FOUND"
    elif family == "unit_scope_precedence":
        data = {"quantity": 3 + n, "field_unit": ["cm", None, None, "mm"][v], "message_unit": ["m", "cm", None, "m"][v], "document_unit": ["mm", "m", None, "cm"][v], "millimeters_per_unit": {"m": 1000, "cm": 10, "mm": 1}}
        rule = "单位优先级field_unit>message_unit>document_unit，null表示未提供；禁止从数字猜单位。全缺失返回CLARIFY_UNIT，否则换算整数毫米。"
        unit = next((data[k] for k in ("field_unit", "message_unit", "document_unit") if data[k] is not None), None)
        answer = data["quantity"] * data["millimeters_per_unit"][unit] if unit else "CLARIFY_UNIT"
    else:
        raise ValueError("unknown family")
    question = "以下为AI合成任务，所有规则和事实都在本题。规则：" + rule + " 数据：" + _json(data)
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
    manifest = {"schema_version": VERSION, "provenance": "ai_synthetic", "request_count": 60, "family_count": 15, "partition_counts": {"train": 40, "validation": 20}, "domain_counts": dict(Counter(r["domain"] for r in requests)), "files": {name: _sha(root / name) for name in DATA_FILES}, "schemas": {name: _sha(Path(schema_directory) / name) for name in SCHEMA_FILES}, "protocol_source_sha256": _sha(__file__), "verifier_source_sha256": _sha(Path(__file__).with_name("pilot_verifiers.py")), "data_ready": True, "execution_ready": False, "training_ready": False, "outcome_count": 0, "input_max_tokens_recommended": 4096, "max_new_tokens_recommended": 128, "expansion_gates": EXPANSION_GATES, "scope": "ai_synthetic_feasibility_only", "input_policy": "generated_in_memory_no_existing_partition_reads"}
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
    _check_schema(manifest, schemas["hard-manifest.schema.json"])
    if manifest["schemas"] != {name: _sha(Path(schema_directory) / name) for name in SCHEMA_FILES}:
        raise ValueError("schema drift")
    if manifest["protocol_source_sha256"] != _sha(__file__) or manifest["verifier_source_sha256"] != _sha(Path(__file__).with_name("pilot_verifiers.py")):
        raise ValueError("source drift")
    if manifest["files"] != {name: _sha(root / name) for name in DATA_FILES}:
        raise ValueError("data hash drift")
    data = {}
    for name in DATA_FILES:
        data[name] = [_load(line) for line in (root / name).read_text().splitlines()]
        schema = "hard-request.schema.json" if name.startswith("requests/") else "hard-" + name.replace("s.jsonl", ".schema.json")
        for row in data[name]:
            _check_schema(row, schemas[schema])
            if name.startswith("requests/") and row["split"] != Path(name).stem:
                raise ValueError("partition filename mismatch")
    rows = data[DATA_FILES[0]] + data[DATA_FILES[1]]
    validate_seed(rows, data["rubrics.jsonl"], data["verifiers.jsonl"])
    expected = build_seed()
    if any(sorted(a, key=_json) != sorted(b, key=_json) for a, b in zip((rows, data["rubrics.jsonl"], data["verifiers.jsonl"]), expected)):
        raise ValueError("deterministic content drift")
    if manifest["expansion_gates"] != EXPANSION_GATES or manifest["domain_counts"] != dict(Counter(r["domain"] for r in rows)):
        raise ValueError("manifest policy or statistics drift")
    return manifest
