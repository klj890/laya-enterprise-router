"""Replay scope-aware retrieval, verification, and dependencies on a synthetic index."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
from threading import Lock
from time import perf_counter

from transformers import AutoTokenizer

from enterprise_router.long_dispatch import RetryableRetrievalError, replay_dispatch
from enterprise_router.pilot_verifiers import verify_output
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.replay_metrics import measure_replay
from validate_compositional_routing import request_text, structural
from validate_crossed_evidence_relevance import digest


DOMAINS = (
    ("篓盒", ("复核间隔", "交接签条"), ("两日", "花边联"), ("五日", "蓝纹联"), ("一日", "底签"), "七日"),
    ("弧轨", ("回柜时刻", "核验工具"), ("十六点", "圆口规"), ("十五点", "板卡规"), ("十四点", "滑尺"), "十三点"),
    ("垫片", ("保管地点", "捆扎方式"), ("东柜", "双绕带"), ("西柜", "扣绳"), ("样柜", "单绕带"), "南柜"),
)
VARIANTS = ("complete", "conflict_beyond_top2", "missing_field", "other_tenant_only", "old_revision_only",
            "body_drift", "index_only_field", "generation_value_drift", "lost_conflicting_result", "missing_trusted_lookup")
ARMS = ("text_only_top2", "scoped_top2", "complete_scoped", "text_key_only",
        "without_complete_snapshot", "citation_only")
VALUE = re.compile(r"「([^」]+)」")


@dataclass(frozen=True)
class Scope:
    tenant: str
    subject: str
    revision: str
    fields: tuple[str, str]
    as_of: int


@dataclass(frozen=True)
class Lookup:
    query: str
    scope: Scope
    snapshot_id: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    tenant: str
    subject: str
    revision: str
    field: str
    valid_from: int
    valid_until: int | None
    kind: str
    text: str


def eligible(doc, scope):
    return (doc.tenant == scope.tenant and doc.subject == scope.subject and doc.revision == scope.revision
            and doc.field in scope.fields and doc.kind == "rule" and doc.valid_from <= scope.as_of
            and (doc.valid_until is None or scope.as_of < doc.valid_until))


def make_docs(subject, fields, first, second, old, conflicting, variant):
    def rows(prefix, tenant, revision, values, start, end, kind="rule"):
        return [Document(f"{prefix}-{index}", tenant, subject, revision, field, start, end, kind,
                         f"交接手册查询 {subject} {field} 现行签发条款。规定的值是「{value}」。")
                for index, (field, value) in enumerate(zip(fields, values, strict=True), 1)]

    current = rows("m-current", "demo-a", "r2", first, 30, None)
    alternate = rows("a-other-tenant", "demo-b", "r2", second, 30, None)
    historic = rows("b-history", "demo-a", "r1", old, 10, 30)
    future = rows("c-future", "demo-a", "r2", old, 50, None)
    index = rows("d-index", "demo-a", "r2", old, 30, None, "index")
    if variant in ("missing_field", "index_only_field"):
        current.pop()
    elif variant in ("other_tenant_only", "old_revision_only"):
        current.clear()
    if variant == "other_tenant_only":
        historic.clear()
    if variant in ("conflict_beyond_top2", "lost_conflicting_result"):
        current.append(Document("z-conflict", "demo-a", subject, "r2", fields[0], 30, None, "rule",
                                f"{subject}补签记录。{fields[0]}应为「{conflicting}」。"))
    return tuple(current + alternate + historic + future + (index if variant == "index_only_field" else []))


def make_cases():
    for subject, fields, first, second, old, conflicting in DOMAINS:
        for variant in VARIANTS:
            docs = make_docs(subject, fields, first, second, old, conflicting, variant)
            latest = Scope("demo-a", subject, "r2", fields, 40)
            other = Scope("demo-b", subject, "r2", fields, 40)
            historic = Scope("demo-a", subject, "r1", fields, 20)
            old_time = Scope("demo-a", subject, "r2", fields, 50)
            text = f"交接手册查询 {subject} {' '.join(fields)}"
            title = f"请查{subject}的{fields[0]}和{fields[1]}。"
            focus_ok = variant == "complete"
            primary_status = "completed" if focus_ok else ("failed" if variant in ("body_drift", "generation_value_drift",
                                                                                 "lost_conflicting_result") else "abstained")
            for size in (2, 4, 8):
                tasks = [title, "仅在上一项成功完成后，读取交接登记板的最新时间。"]
                scopes = [latest, None]
                gold = [primary_status, "completed" if focus_ok else "dependency_blocked"]
                answers = [dict(zip(fields, first, strict=True)) if focus_ok else None, None]
                if size >= 4:
                    tasks.extend((title, f"用手册核实{subject}的{fields[1]}和{fields[0]}。"))
                    scopes.extend((other, replace(other, fields=fields[::-1])))
                    gold.extend(("completed", "completed"))
                    answers.extend([dict(zip(fields, second, strict=True))] * 2)
                if size == 8:
                    tasks.extend((f"核验{subject}在旧交接时点的两项规则。", f"核验{subject}在下一交接时点的两项规则。",
                                  "读取前台看板此刻的队列号。", "把标题『交接演练已完结』译成英文。"))
                    scopes.extend((historic, old_time, None, None))
                    # At t=50 the future document becomes operative. If current docs
                    # are also present they create a conflicting value.
                    future_conflict = variant not in ("other_tenant_only", "old_revision_only")
                    gold.extend(("abstained" if variant == "other_tenant_only" else "completed",
                                 "abstained" if future_conflict else "completed", "completed", "completed"))
                    answers.extend((None if variant == "other_tenant_only" else dict(zip(fields, old, strict=True)),
                                    None if future_conflict else dict(zip(fields, old, strict=True)), None, None))
                yield {"id": f"{subject}:{variant}:{size}", "content": request_text(tasks, []), "texts": tasks,
                       "query": text, "scopes": scopes, "docs": docs, "variant": variant,
                       "statuses": gold, "answers": answers}


def verify_and_generate(hits, scope, snapshot, method, corrupt_answer):
    if method != "text_only_top2":
        if any(not eligible(doc, scope) or snapshot.get(doc.doc_id) != digest(asdict(doc)) for doc in hits):
            return {"status": "failed", "reason": "scope_or_document_identity_mismatch"}
    values, cited = defaultdict(set), defaultdict(set)
    first_values = {}
    for doc in hits:
        if doc.field not in scope.fields:
            continue
        if method == "text_only_top2" and values[doc.field]:
            continue
        body_values = VALUE.findall(doc.text)
        if len(body_values) != 1:
            return {"status": "failed", "reason": "unreadable_source_value"}
        value = body_values[0]
        first_values.setdefault(doc.field, value)
        values[doc.field].add(value)
        cited[doc.field].add(doc.doc_id)
    if any(len(values[field]) != 1 for field in scope.fields):
        return {"status": "abstained", "reason": "missing_or_conflicting_evidence"}
    expected = {"values": {field: next(iter(values[field])) for field in scope.fields},
                "citations": {field: sorted(cited[field]) for field in scope.fields}}
    generated = {"values": first_values, "citations": {field: sorted(cited[field]) for field in scope.fields}}
    if corrupt_answer:
        generated["values"][scope.fields[0]] = "生成夹具的虚构值"
    expected_check = expected if method != "citation_only" else {"citations": expected["citations"]}
    observed_check = generated if method != "citation_only" else {"citations": generated["citations"]}
    scored = verify_output(json.dumps(observed_check), {"kind": "strict_json_exact_v1", "expected": expected_check})
    if scored["status"] != "pass":
        return {"status": "failed", "reason": "answer_evidence_mismatch"}
    return {"status": "completed", "result": generated}


def run_case(case, tokenizer, method, *, include_trace=False, max_retrieval_retries=0, validate_in_retrieval=False):
    if validate_in_retrieval and method != "complete_scoped":
        raise ValueError("Acquisition validation requires an exhaustive scoped lookup")
    plan = structural(tokenizer, case["content"], case["texts"])
    manifest = {doc.doc_id: digest(asdict(doc)) for doc in case["docs"]}
    snapshot_id = digest(manifest)
    registered, rows, tools, direct = {}, [], {}, []
    scoped = method not in ("text_only_top2", "text_key_only")
    first_scope = next(scope for scope in case["scopes"] if scope is not None)
    by_key = {}
    for task, scope in zip(plan["tasks"], case["scopes"], strict=True):
        key = task["subtask_id"]
        action = "retrieve" if scope else "skip"
        query = None
        if scope:
            query = case["query"]
            if scoped and not (case["variant"] == "missing_trusted_lookup" and key == "subtask-1"):
                registered[key] = Lookup(query, replace(scope, fields=tuple(sorted(scope.fields))), snapshot_id)
        elif key in ("subtask-2", "subtask-7"):
            tools[key] = lambda: {"fixture": "read_only"}
        else:
            direct.append(key)
        rows.append({**task, "action": action, "retrieval_query": query})
        by_key[key] = scope
    raw_cross_tenant = Counter()
    attempts = Counter()
    attempt_lock = Lock()

    def retrieve(query):
        if isinstance(query, Lookup):
            if query.snapshot_id != snapshot_id:
                raise ValueError("Lookup refers to a different snapshot")
            scope, text = query.scope, query.query
        else:
            scope, text = first_scope, query
        with attempt_lock:
            attempts[query] += 1
            attempt = attempts[query]
        focus = replace(scope, fields=first_scope.fields) == first_scope
        fault = case.get("retrieval_fault") if focus else None
        if fault == "persistent_timeout" or (fault == "timeout_once" and attempt == 1):
            raise TimeoutError("synthetic timeout")
        candidates = [doc for doc in case["docs"] if method == "text_only_top2" or eligible(doc, scope)]
        # The exact title and both field names matter more than a supplement's phrasing.
        words = text.split()
        ranked = sorted(candidates, key=lambda doc: (-sum(word in doc.text for word in words), doc.doc_id))
        hits = ranked[:2] if method in ("text_only_top2", "scoped_top2") else ranked
        if focus:
            if case["variant"] == "body_drift":
                hits = [replace(doc, text=VALUE.sub("「传输漂移值」", doc.text)) if doc.doc_id == "m-current-1" else doc
                        for doc in hits]
            if case["variant"] == "lost_conflicting_result" and (not validate_in_retrieval or attempt == 1):
                hits = [doc for doc in hits if doc.doc_id != "z-conflict"]
            if fault == "partial_once" and attempt == 1:
                hits = [doc for doc in hits if doc.doc_id != "m-current-2"]
        if validate_in_retrieval:
            expected_ids = {doc.doc_id for doc in case["docs"] if eligible(doc, scope)}
            if ({doc.doc_id for doc in hits} < expected_ids
                    and all(eligible(doc, scope) and manifest.get(doc.doc_id) == digest(asdict(doc)) for doc in hits)):
                raise RetryableRetrievalError("response is missing snapshot records")
        return hits

    def complete(task, source, parents):
        key = task["subtask_id"]
        scope = by_key[key]
        if scope is None:
            if key == "subtask-2" and (set(parents) != {"subtask-1"} or "values" not in parents["subtask-1"]):
                return {"status": "failed", "reason": "invalid_parent_payload"}
            return {"status": "completed", "result": {"fixture": key}}
        raw_cross_tenant[key] += sum(doc.tenant != scope.tenant for doc in source)
        if method in ("complete_scoped", "text_key_only", "citation_only"):
            expected_ids = {doc.doc_id for doc in case["docs"] if eligible(doc, scope)}
            if {doc.doc_id for doc in source} != expected_ids:
                return {"status": "failed", "reason": "incomplete_scoped_snapshot"}
        corrupt = key == "subtask-1" and case["variant"] == "generation_value_drift"
        return verify_and_generate(source, scope, manifest, method, corrupt)

    payload = {**plan, "status": "classified_structural_only", "tasks": rows}
    dispatched = replay_dispatch(payload, retrieve, tool_fixtures=tools, complete=complete, direct_task_ids=direct,
                                 retrieval_requests=registered if scoped else None, include_trace=include_trace,
                                 max_retrieval_retries=max_retrieval_retries)
    statuses = [row["status"] for row in dispatched["tasks"]]
    correct = []
    for row, status, answer in zip(dispatched["tasks"], case["statuses"], case["answers"], strict=True):
        matches = row["status"] == status
        if matches and answer is not None:
            matches = row["result"]["values"] == answer
        correct.append(matches)
    counts = Counter(requests=1, tasks=len(rows), all_outcomes_correct=all(correct),
                     correct_tasks=sum(correct), exact_status_vector=statuses == case["statuses"],
                     rag_dispatches=dispatched["rag_dispatch_count"], tool_dispatches=dispatched["tool_dispatch_count"],
                     trusted_lookup_missing=sum(row.get("reason") == "missing_trusted_retrieval_request"
                                                for row in dispatched["tasks"]),
                     cross_tenant_docs_received=sum(raw_cross_tenant.values()),
                     wrong_accepted_answers=sum(scope is not None and row["status"] == "completed" and not passed
                                                for scope, row, passed in zip(case["scopes"], dispatched["tasks"], correct, strict=True)),
                     unblocked_wrong_dependency=case["statuses"][1] == "dependency_blocked" and statuses[1] == "completed")
    if not include_trace:
        return counts, None
    reference = []
    offset = 0
    for index, (text, scope) in enumerate(zip(case["texts"], case["scopes"], strict=True), 1):
        stop = offset + len(f"{index}. {text}")
        mode = "retrieve" if scope else "live_tool" if index in (2, 7) else "direct"
        reference.append({"subtask_id": f"subtask-{index}", "gold_action": "retrieve" if scope else "skip",
                          "expected_execution": mode, "text": text, "source_span": [offset, stop],
                          "dependencies": ["subtask-1"] if index == 2 else []})
        offset = stop + 1
    verification = {row["subtask_id"]: matched for row, matched in zip(dispatched["tasks"], correct, strict=True)
                    if row["status"] == "completed"}
    return counts, measure_replay(reference, payload, dispatched, verification)


def panel_sha256(panel):
    return digest([{**case, "docs": [asdict(doc) for doc in case["docs"]],
                    "scopes": [asdict(scope) if scope else None for scope in case["scopes"]]} for case in panel])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/run-3/tokenizer"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    load_ms = (perf_counter() - started) * 1000
    panel = list(make_cases())
    started = perf_counter()
    run_case(panel[0], tokenizer, "complete_scoped")
    first_ms = (perf_counter() - started) * 1000
    results = {}
    for method in ARMS:
        sizes, variants, elapsed = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
        for case in panel:
            started = perf_counter()
            counts, _ = run_case(case, tokenizer, method)
            size = len(case["texts"])
            elapsed[size].append((perf_counter() - started) * 1000)
            sizes[size].update(counts)
            variants[case["variant"]].update(counts)
            if method == "complete_scoped":
                expected_queries = {2: 1, 4: 2, 8: 4}[size] - (case["variant"] == "missing_trusted_lookup")
                if (not counts["all_outcomes_correct"] or counts["rag_dispatches"] != expected_queries
                        or counts["cross_tenant_docs_received"]):
                    raise ValueError(f"Scoped retrieval or factual verification drift: {case['id']}")
        results[method] = {"by_size": sizes, "by_variant": variants,
                           "local_warm_p95_ms": {size: round(nearest_rank_percentile(values, .95), 2)
                                                 for size, values in elapsed.items()}}
    report = {
        "scope": "synthetic local index, simulated generation, known authorized scope; no model or network calls",
        "device": "cpu", "model_precision": None, "cold_tokenizer_load_ms": round(load_ms, 2),
        "cold_first_replay_ms": round(first_ms, 2), "requests": len(panel), "tasks": sum(len(case["texts"]) for case in panel),
        "inputs_sha256": panel_sha256(panel),
        "results": results,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
