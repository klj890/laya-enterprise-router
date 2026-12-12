"""Offline deterministic, family-isolated medium seed with private exact answers."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json

from .pilot_verifiers import verify_output

VERSION = "medium-seed-v1"
FAMILIES = {
    "state_arithmetic": ("inventory_event_replay", "tiered_integer_invoice", "workflow_critical_path"),
    "constraint_selection": ("schedule_assignment", "budget_subset_selection", "capacity_route_selection"),
    "policy_resolution": ("effective_policy_resolution", "source_priority_snapshot", "explicit_supersession_chain"),
    "context_aggregation": ("ledger_filtered_aggregate", "cross_table_join_lookup", "context_event_state"),
    "clarification": ("conditional_required_fields", "ambiguous_entity_resolution", "unit_scope_precedence"),
}
VALIDATION_FAMILIES = {families[-1] for families in FAMILIES.values()}
DATA_FILES = ("requests/train.jsonl", "requests/validation.jsonl", "rubrics.jsonl", "verifiers.jsonl")
SCHEMA_FILES = ("medium-request.schema.json", "medium-rubric.schema.json", "medium-verifier.schema.json", "medium-manifest.schema.json")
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
    """Fresh medium scenarios; solutions computed from visible data."""
    n = v + 1
    if family == "inventory_event_replay":
        events = [{"id": f"e{i}", "delta": (i * 3 + n) % 11 - 3} for i in range(5)]
        data = {"initial": 40 + n * 7, "events": events, "cancelled": ["e2"]}
        rule = "忽略cancelled事件，其余delta加到initial，返回最终库存。"
        answer = data["initial"] + sum(e["delta"] for e in events if e["id"] not in data["cancelled"])
    elif family == "tiered_integer_invoice":
        data = {"quantity": 12 + n * 5, "first_20_price": 8, "remaining_price": 5}
        rule = "累进计费：前20单位每单位8，其余每单位5，返回总费用。"
        answer = min(data["quantity"], 20)*8 + max(data["quantity"]-20, 0)*5
    elif family == "workflow_critical_path":
        nodes = [{"id":"A","duration":n+2,"deps":[]},{"id":"B","duration":4,"deps":["A"]},{"id":"C","duration":n+1,"deps":["A"]},{"id":"D","duration":3,"deps":["B","C"]}]
        data, ends = {"tasks": nodes}, {}
        rule = "无限并行；每任务等全部deps完成，时间从0起，返回全部完成的最短时间。"
        for node in nodes:
            ends[node["id"]] = max((ends[d] for d in node["deps"]), default=0)+node["duration"]
        answer = max(ends.values())
    elif family == "schedule_assignment":
        target = [(0,1,2),(1,2,0),(2,0,1),(1,0,2)][v]
        costs = [[2+n if j == target[i] else 10+i+j+n for j in range(3)] for i in range(3)]
        data = {"costs": costs}
        rule = "3任务分配3工人，每工人恰一次。最小化总成本；平局按工人索引序列字典序最小。返回3位索引串，如012。"
        answer = "".join(map(str,min((sum(costs[i][p[i]] for i in range(3)),p) for p in permutations(range(3)))[1]))
    elif family == "budget_subset_selection":
        values = [[12,11,3,2,1],[2,13,12,3,1],[1,2,14,13,3],[3,1,2,15,14]][v]
        items = [{"id":chr(65+i),"cost":5,"value":values[i]} for i in range(5)]
        data = {"items":items,"budget":10}
        rule = "总cost不超budget，最大化value总和；平局选拼接升序ID字典序最小。返回拼接ID。"
        answer = min((-sum(i["value"] for i in sub),"".join(i["id"] for i in sub)) for k in range(3) for sub in combinations(items,k) if sum(i["cost"] for i in sub)<=10)[1]
    elif family == "capacity_route_selection":
        ids = ["M","B","Z","K","D"]
        routes = [{"id":ids[i],"capacity":10+i*5,"cost":8 if i==v or i==(v+1)%5 else 12+i} for i in range(5)]
        routes = [routes[i] for i in [(2,4,0,3,1),(1,4,2,0,3),(0,3,1,4,2),(3,1,2,0,4)][v]]
        data = {"routes":routes,"demand":10+v*5}
        rule = "仅capacity>=demand；cost最小者胜，平局按id字典序最小。返回id。"
        answer = min((r for r in routes if r["capacity"]>=data["demand"]),key=lambda r:(r["cost"],r["id"]))["id"]
    elif family == "effective_policy_resolution":
        ids = ["P7","P2","P9","P4"]
        policies = [{"id":ids[i],"scope":"team" if i in {v,(v+1)%4} else "global","priority":10 if i==v else 3+i,"start":0,"end":30} for i in range(4)]
        order = [0,2,1,3][v]
        policies = policies[order:] + policies[:order]
        data = {"time":20,"scope":"team","policies":policies}
        rule = "有效区间[start,end)，team优于global，同scope按priority较大选唯一id。"
        answer = max((p for p in policies if p["start"]<=20<p["end"]),key=lambda p:(p["scope"]=="team",p["priority"]))["id"]
    elif family == "source_priority_snapshot":
        records = [{"id":f"S{i}","source":"manual" if i in {1,3} else "system","time":i*4,"value":20+i*n} for i in range(5)]
        data = {"as_of": [5,13,17,9][v],"records":records}
        rule = "只保留time<=as_of；manual优于system，同source选time较大，返回value。"
        answer = max((r for r in records if r["time"]<=data["as_of"]),key=lambda r:(r["source"]=="manual",r["time"]))["value"]
    elif family == "explicit_supersession_chain":
        records = [{"id":f"P{i}","supersedes":f"P{i-1}" if i else None,"active":i<=v,"value":40+i*11+n} for i in range(4)]
        records = records[n%4:]+records[:n%4]
        data = {"records":records,"query_root":"P0"}
        rule = "从query_root沿supersedes反向走到末尾，inactive可穿过不可选；返回链上最远active节点value，列表顺序无意义。"
        current, selected = "P0", None
        while current:
            record = next(r for r in records if r["id"]==current)
            if record["active"]:
                selected = record
            current = next((r["id"] for r in records if r["supersedes"]==current),None)
        answer = selected["value"]
    elif family == "ledger_filtered_aggregate":
        rows = [{"id":f"L{i}","team":"blue" if i%3 else "red","posted":i%4!=0,"amount":i*2+n-3} for i in range(12)]
        data = {"rows":rows}
        rule = "仅team=blue且posted=true的amount求合计，负数也计入。"
        answer = sum(r["amount"] for r in rows if r["team"]=="blue" and r["posted"])
    elif family == "cross_table_join_lookup":
        users = [{"id":f"U{i}","active":i%3!=0} for i in range(4)]
        orders = [{"user_id":f"U{i%4}","paid":i%3!=1,"amount":i+n} for i in range(8)]
        data = {"users":users,"orders":orders}
        rule = "按orders.user_id关联users.id，仅paid=true且user.active=true的amount合计。"
        users_by_id = {u["id"]:u for u in users}
        answer = sum(o["amount"] for o in orders if o["paid"] and users_by_id[o["user_id"]]["active"])
    elif family == "context_event_state":
        events = [{"seq":i,"entity":"target" if i%3 else "other","op":"set" if i==4 else "add","value":i+n} for i in range(10)]
        data = {"initial":10,"events":list(reversed(events)),"retracted_seq":[7]}
        rule = "仅target且未撤回，按seq升序，set替换当前值，add累加，返回最终值。"
        answer = 10
        for e in sorted(data["events"],key=lambda e:e["seq"]):
            if e["entity"]=="target" and e["seq"] not in data["retracted_seq"]:
                answer = e["value"] if e["op"]=="set" else answer+e["value"]
    elif family == "conditional_required_fields":
        provided = [{"amount":1},{"amount":2,"currency":"CNY"},{"currency":"CNY","account":"A"},{"amount":4,"currency":"CNY","account":"A"}][v]
        data = {"provided":provided,"required":["amount","currency","account"]}
        rule = "provided有字段即已提供。返回字典序最小的缺失required字段；全有返回READY。"
        missing = sorted(set(data["required"])-provided.keys())
        answer = missing[0] if missing else "READY"
    elif family == "ambiguous_entity_resolution":
        entities = [{"id":"E7","name":"Lee","region":"east"},{"id":"E2","name":"Lee","region":"west"},{"id":"E9","name":"Sam","region":"east"},{"id":"E4","name":"Jo","region":"west"}]
        query = [{"name":"Lee"},{"name":"Sam"},{"name":"Lee","region":"west"},{"name":"Nobody"}][v]
        entities = entities[v:]+entities[:v]
        data = {"entities":entities,"query":query}
        rule = "query全部字段精确匹配；唯一返回id，多匹配返回CLARIFY，零匹配返回NOT_FOUND。"
        matches = [e for e in entities if all(e[k]==val for k,val in query.items())]
        answer = matches[0]["id"] if len(matches)==1 else "CLARIFY" if matches else "NOT_FOUND"
    elif family == "unit_scope_precedence":
        data = {"quantity":n+2,"field_unit":["cm",None,None,"mm"][v],"message_unit":["m","cm",None,"m"][v],"document_unit":["mm","m",None,"cm"][v],"millimeters_per_unit":{"m":1000,"cm":10,"mm":1}}
        rule = "单位优先field_unit>message_unit>document_unit，null表示缺失；全缺失返回CLARIFY_UNIT，否则返回整数毫米。"
        unit = next((data[k] for k in ("field_unit","message_unit","document_unit") if data[k] is not None),None)
        answer = data["quantity"]*data["millimeters_per_unit"][unit] if unit else "CLARIFY_UNIT"
    else:
        raise ValueError("unknown family")
    question = "以下为AI合成任务，全部规则和事实都在本题。规则："+rule+" 数据："+_json(data)
    question += ' 只输出严格JSON对象，唯一字段answer，值为整数或规则规定的短ID；不要解释、代码块或额外字段。'
    return question, {"answer":answer}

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
    _check_schema(manifest, schemas["medium-manifest.schema.json"])
    if manifest["schemas"] != {name: _sha(Path(schema_directory) / name) for name in SCHEMA_FILES}:
        raise ValueError("schema drift")
    if manifest["protocol_source_sha256"] != _sha(__file__) or manifest["verifier_source_sha256"] != _sha(Path(__file__).with_name("pilot_verifiers.py")):
        raise ValueError("source drift")
    if manifest["files"] != {name: _sha(root / name) for name in DATA_FILES}:
        raise ValueError("data hash drift")
    data = {}
    for name in DATA_FILES:
        data[name] = [_load(line) for line in (root / name).read_text().splitlines()]
        schema = "medium-request.schema.json" if name.startswith("requests/") else "medium-" + name.replace("s.jsonl", ".schema.json")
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
