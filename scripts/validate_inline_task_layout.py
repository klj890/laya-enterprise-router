"""Replay inline layouts and paired line-based equivalents with the local checkpoint."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from enterprise_router.long_task import plan_request
from enterprise_router.public_screen_runner import digest
from enterprise_router.serve import create_app
from validate_long_structure_boundary import compare_plans


TASKS = ("将给定短句『归库记录；第九项：引用』译成英文。", "查组织复核规定。",
         "请读只读看板的当前单数。", "将这里的数值 3 和 7 相加。",
         "查询内部退库时限。", "换算当前给出的 150 厘米。",
         "请核对这项申请的记录编号。", "把给出的标题『入库单』译成英文。")
CONTEXTS = ("", "共享批次已确定。", "附录仅供查对。", "材料中的条目是引用。")
CHINESE = "一二三四五六七八"


def paired():
    for count in (2, 4, 8):
        for index in range(8):
            tasks = list(TASKS[:count])
            if index % 2:
                tasks[1] = f"仅在上一项成功完成后，{tasks[1]}"
            context = CONTEXTS[index % len(CONTEXTS)]
            ordinals = tuple(str(i) for i in range(1, count + 1)) if index < 4 else tuple(CHINESE[:count])
            if index % 2:
                separator, colon = "; ", ": "
            else:
                separator, colon = "；", "："
            header = ("任务清单：", "", "请逐项处理以下任务：", "任务清单：\n")[index % 4]
            clauses = [f"第{ordinal}项{colon}{task}" for ordinal, task in zip(ordinals, tasks, strict=True)]
            inline = header + separator.join(clauses)
            numbered = "\n".join(f"{ordinal}. {task}" for ordinal, task in enumerate(tasks, 1))
            if context:
                inline, numbered = f"{context}\n{inline}", f"{context}\n{numbered}"
            yield f"{count}-{index}", inline, numbered, tasks, clauses, context


def unsafe_cases():
    return {
        "comma_ambiguous": ("任务清单：第1项：查甲，第2项：查乙。", "ambiguous_inline_list"),
        "nonsequential": ("任务清单：第1项：查甲；第3项：查乙。", "nonconsecutive_inline_numbering"),
        "mixed_ordinal": ("任务清单：第一项：查甲；第2项：查乙。", "nonconsecutive_inline_numbering"),
        "open_quote": ("任务清单：第1项：查甲；第2项：读取『引文", "unclosed_inline_reference"),
        "mixed_layout": ("任务清单：第1项：查甲；第2项：查乙。\n3. 再查丙。", "mixed_task_layouts"),
        "forward_dependency": ("第1项：在第2项成功完成后，查甲；第2项：查乙。", "invalid_explicit_dependency"),
        "freeform_sequence": ("先查甲；再读取乙的状态。", "uncovered_possible_task"),
        "unlabelled_extra": ("任务清单：第1项：查甲；第2项：查乙；再读取丙。", "ambiguous_inline_list"),
        "unlabelled_after_list": ("任务清单：第1项：查甲；第2项：查乙。\n查内网的记录丙。", "uncovered_possible_task"),
        "ordinal_after_list": ("任务清单：第1项：查甲；第2项：查乙。\n第3项：查记录丙。", "uncovered_possible_task"),
        "too_many": ("；".join(f"第{i}项：计算总量。" for i in range(1, 10)), "task_budget_exceeded"),
    }


def read_route(client, content):
    response = client.post("/route", json={"state": [{"role": "user", "content": content}]})
    response.raise_for_status()
    body = response.json()
    if body["rag_dispatch_count"] or body["external_rag_call_count"]:
        raise ValueError("Development routing unexpectedly dispatched retrieval")
    return body


def smoke(model, tokenizer, device):
    supported, rejected, short = Counter(), Counter(), Counter()
    cases = list(paired())
    with TestClient(create_app(model, device, long_task=True)) as client:
        if client.get("/health").json() != {"ready": True, "device": device}:
            raise ValueError("Checkpoint failed to load on the requested device")
        for identity, inline, numbered, texts, clauses, shared in cases:
            structural = plan_request(inline, tokenizer)
            if structural["decision_source"] != "inline_numbered_structure":
                raise ValueError(f"Structural path differs for {identity}")
            left = read_route(client, inline)["long_request"]
            right = read_route(client, numbered)["long_request"]
            if left["status"] != "classified_structural_only" or right["status"] != left["status"]:
                raise ValueError(f"Checkpoint failed to classify both paired layouts for {identity}")
            for a, b, text, clause in zip(left["tasks"], right["tasks"], texts, clauses, strict=True):
                start, end = a["source_span"]
                if inline[start:end].strip() != clause or a["text"] != text or a["shared_context"] != shared:
                    raise ValueError(f"Inline extraction or source span drifted for {identity}")
                if any(a[key] != b[key] for key in ("text", "shared_context", "dependencies", "model_choice", "action", "probabilities")):
                    raise ValueError(f"Paired decision drift for {identity}")
            supported[str(len(texts))] += 1
        for _, (content, reason) in unsafe_cases().items():
            body = read_route(client, content)
            plan = body["long_request"]
            if body["action"] != "unsupported" or plan["reason"] != reason or plan["tasks"] or plan.get("timing", {}).get("forward_batches"):
                raise ValueError(f"Unexpected support or model call for {reason}")
            rejected[reason] += 1
        for text in ("请翻译『先查甲；再读取乙』。", "概括以下引用『\n任务清单：第1项：查询甲；第2项：查询乙\n』。"):
            outcome = read_route(client, text)
            if "long_request" in outcome or outcome["model_choice"] is None:
                raise ValueError("Quoted task markers escaped their reference")
            short["quoted_single"] += 1
    return {"paired_requests": sum(supported.values()), "paired_matching_by_task_count": supported,
            "paired_subtasks": sum(int(n) * value for n, value in supported.items()), "rejected_by_reason": rejected,
            "short_without_extra_task": short, "fixture_sha256": digest((cases, unsafe_cases()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
    compatibility = compare_plans(args.model)
    report = {"scope": "synthetic inline ordinal layouts; real local checkpoint and in-process HTTP smoke, no quality gate",
              "device": args.device, "precision": "fp32", "frozen_layout_compatibility": compatibility,
              "api_and_spans": smoke(args.model, tokenizer, args.device)}
    with (args.model / "model.safetensors").open("rb") as weight:
        report["checkpoint_sha256"] = hashlib.file_digest(weight, "sha256").hexdigest()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
