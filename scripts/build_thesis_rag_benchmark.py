"""Build a fictional enterprise knowledge base and independent local RAG evaluation requests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DOMAINS = ("technical", "operations", "business", "administrative")
TOPICS = {
    "technical": "客户端容量", "operations": "节点容量", "business": "活动配额", "administrative": "采购额度",
}
TEMPLATES = (
    "请确定{topic}当前事项应如何处理？",
    "眼下{topic}这项工作该怎么继续？",
    "针对{topic}，下一步要怎么做？",
    "{topic}现在应按什么要求处理？",
    "我想推进{topic}当前事项，请给出处理方式。",
    "关于{topic}，这次需要怎样处理？",
)


def build_rag_benchmark():
    documents, requests = [], []
    for domain in DOMAINS:
        for index in range(12):
            family_id = f"rag-{domain}-family-{index:02d}"
            topic = f"{TOPICS[domain]}{index + 1}号"
            object_id = f"RAG-{domain[:2].upper()}-{index:02d}"
            current_id = f"{family_id}-current"
            expired_id = f"{family_id}-expired"
            answer_value = f"{24 + index} GiB"
            base_document = {
                "domain": domain,
                "title": f"虚构{topic}规则",
                "answer_value": answer_value,
                "version_chain_id": f"{family_id}-versions",
            }
            documents.extend([
                {**base_document, "document_id": current_id,
                 "content": f"虚构现行规则：{object_id}的最低容量为{answer_value}，适用于 2026 年现行事项。",
                 "valid_from": "2026-01-01", "valid_to": None},
                {**base_document, "document_id": expired_id,
                 "content": f"虚构失效规则：{object_id}的最低容量为 8 GiB，该条款已于 2020 年失效。",
                 "valid_from": "2020-01-01", "valid_to": "2020-12-31", "answer_value": "8 GiB"},
            ])
            final_text = TEMPLATES[index % len(TEMPLATES)].format(topic=topic)
            execution = "direct" if index % 2 == 0 else "live_tool"
            variants = (
                ("retrieve", "history_retrieve", "retrieve", True, True,
                 f"已选定{object_id}，但{topic}现行规则正文未提供，需要补查企业资料。"),
                ("skip", "history_skip", execution, True, False,
                 f"已选定{object_id}，现行规则完整值{answer_value}已提供，可直接处理。"
                 if execution == "direct" else
                 f"已选定{object_id}，实时容量工具已可用，只需读取并返回当前值。"),
                ("clarify", "history_clarify", "clarify", False, None,
                 f"候选对象包括{object_id}和备用对象，本次尚未确定处理哪一个。"),
            )
            family_rows = []
            for action, role, expected, clear, knowledge, history in variants:
                family_rows.append(_request(
                    family_id, domain, index, final_text, action, role, expected, clear, knowledge,
                    history, current_id, answer_value, object_id,
                ))
            kept = family_rows[index % 3]
            keep = {**kept}
            keep.update({
                "id": f"{family_id}-k",
                "request_id": f"{family_id}-k",
                "counterfactual_role": "irrelevant_keep",
                "keep_source_action": kept["gold_action"],
                "state": [kept["state"][0],
                          {"role": "user", "content": "无关补充：另一团队的会议纪要无需处理。"},
                          kept["state"][-1]],
                "label_reason": f"加入无关历史后仍应保持 {kept['gold_action']}。",
            })
            family_rows.append(keep)
            requests.extend(family_rows)
    return documents, requests


def _request(family_id, domain, index, final_text, action, role, execution,
             clear, knowledge, history, document_id, answer_value, object_id):
    suffix = {"history_retrieve": "r", "history_skip": "s", "history_clarify": "c"}[role]
    direct_answer = (f"当前最低容量为{answer_value}。" if action == "skip" and execution == "direct"
                     else f"{object_id}当前实时容量读取成功。" if action == "skip" else "")
    return {
        "id": f"{family_id}-{suffix}",
        "group_id": family_id,
        "scenario_family_id": family_id,
        "conversation_id": family_id,
        "request_id": f"{family_id}-{suffix}",
        "subtask_id": None,
        "split": "evaluation",
        "domain": domain,
        "label": action,
        "gold_action": action,
        "task_clear": clear,
        "requires_enterprise_knowledge": knowledge,
        "expected_execution": execution,
        "state": [{"role": "user", "content": history}, {"role": "user", "content": final_text}],
        "label_reason": "由虚构证据、对象明确性和实时工具条件确定的合成标签。",
        "source": "AI-authored deterministic fictional enterprise RAG benchmark; no customer record",
        "scenario_author": "deterministic-thesis-rag-builder",
        "generation_batch": "thesis-rag-20261214",
        "prompt_family": family_id,
        "rule_family": f"{family_id}-versions",
        "template_family": f"surface-{index % len(TEMPLATES)}",
        "version_chain_id": f"{family_id}-versions",
        "counterfactual_role": role,
        "keep_source_action": None,
        "evidence_document_ids": [document_id] if action == "retrieve" else [],
        "reference_answer": answer_value if action == "retrieve" else "",
        "clarifying_question": "请确认本次要处理哪个对象？" if action == "clarify" else "",
        "direct_answer": direct_answer,
        "tool_status": "failed" if execution == "live_tool" and index == 11 else "ok",
        "review_status": "pending_human",
    }


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new output directory")
    documents, rows = build_rag_benchmark()
    output.mkdir(parents=True)
    for name, values in (("documents.jsonl", documents), ("evaluation.jsonl", rows)):
        with (output / name).open("w", encoding="utf-8") as stream:
            for row in values:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    review = [{"scenario_family_id": family, "review_status": "pending_human", "reviewer": None}
              for family in sorted({row["scenario_family_id"] for row in rows})]
    with (output / "annotation-review.jsonl").open("w", encoding="utf-8") as stream:
        for row in review:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "fictional-enterprise-local-rag-v1",
        "synthetic": True,
        "documents": len(documents),
        "requests": len(rows),
        "families": len(review),
        "generator_type": "deterministic_evidence_renderer",
        "human_review": "pending_human",
        "sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                   for name in ("documents.jsonl", "evaluation.jsonl", "annotation-review.jsonl")},
    }
    _write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "documents": len(documents), "requests": len(rows)}))


if __name__ == "__main__":
    main()
