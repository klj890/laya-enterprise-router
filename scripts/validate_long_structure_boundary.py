"""Replay structural boundary cases through the real local development API."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from enterprise_router.long_task import plan_request
from enterprise_router.serve import create_app


BASELINE_REVISION = "e7dd0e750e107249a27f3cbd94952ba1e10360f1"
QUOTE = "```text\n1. 引用值班指令\n另外，请读取引用里的监控项\n```"
SCENARIOS = {
    "quoted_single": (f"请概括下面这份引用。\n{QUOTE}", 0, None),
    "quoted_plus_numbered": (f"用下面的引用作为背景。\n{QUOTE}\n1. 总结背景两句\n2. 查公司复核标准", 2, None),
    "unnumbered_extra": ("先计算给出的数字总和。\n另外，请查询当前队列深度。", 0, "uncovered_possible_task"),
    "single_connector": ("另外，请查询当前队列深度。", 0, None),
    "unclosed_fence": ("请处理以下请求。\n```text\n参考\n1. 计算总数\n2. 核对内部标准", 0, "unclosed_reference_fence"),
    "malformed_numbering": ("1.\n继续给出的说明\n2. 查询队列深度", 0, "no_local_semantic_splitter"),
    "chinese_list": ("1、读取状态\n2、仅在上一项成功完成后，查内部标准", 2, None),
    "parenthesized_list": ("（1）读取状态\n（2）查内部标准", 2, None),
    "mixed_numbering": ("1. 读取状态\n2、查内部标准", 0, "mixed_numbering_style"),
    "explicit_dependencies": ("1. 核对标准A\n2. 核对标准B\n3. 在第1项和第2项成功完成后，核对标准C", 3, None),
    "forward_dependency": ("1. 在第2项成功完成后，读取数据A\n2. 读取数据B", 0, "invalid_explicit_dependency"),
    "headed_bullets": ("## 任务清单\n- 读取状态\n- 仅在上一项成功完成后，查内部标准", 2, None),
    "unscoped_bullets": ("- 读取状态\n- 查内部标准", 0, "ambiguous_bullet_list"),
    "nested_numbered_list": ("1. 读取状态A\n   - 另外读取状态B\n2. 查内部标准", 0, "ambiguous_bullet_list"),
}


def compare_plans(model):
    tokenizer = AutoTokenizer.from_pretrained(model / "tokenizer", local_files_only=True)
    source = subprocess.check_output(["git", "show", f"{BASELINE_REVISION}:src/enterprise_router/long_task.py"], text=True)
    prior = {}
    exec(compile(source, "prior_long_task.py", "exec"), prior)
    summaries = {}
    for split in ("train", "validation"):
        raw = (Path("data-v3-long") / f"{split}.jsonl").read_bytes()
        rows = list(map(json.loads, raw.splitlines()))
        for row in rows:
            text = row["state"][-1]["content"]
            if row["split"] != split or plan_request(text, tokenizer) != prior["plan_request"](text, tokenizer):
                raise ValueError(f"Structural plan drift for {row['id']}")
        summaries[split] = {"identical_plans": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
    return summaries


def smoke(model, device):
    results = {}
    with TestClient(create_app(model, device, long_task=True)) as client:
        if client.get("/health").json() != {"ready": True, "device": device}:
            raise RuntimeError(f"Runtime did not start on {device}")
        for name, (content, count, reason) in SCENARIOS.items():
            response = client.post("/route", json={"state": [{"role": "user", "content": content}]})
            response.raise_for_status()
            body = response.json()
            long = body.get("long_request")
            if body["external_rag_call_count"] or body["rag_dispatch_count"]:
                raise ValueError("Unexpected retrieval dispatch")
            if count == 0 and reason is None:
                if long is not None or body["model_choice"] not in ("retrieve", "skip", "clarify"):
                    raise ValueError(f"Standalone request interpreted as multi-task for {name}")
            elif (long is None or len(long["tasks"]) != count or long.get("reason") != reason
                  or (reason and body["action"] != "unsupported")):
                raise ValueError(f"Structural route differs for {name}")
            elif any(set(task["probabilities"]) != {"retrieve", "skip", "clarify"} for task in long["tasks"]):
                raise ValueError("Missing classification probabilities on structural path")
            elif name == "quoted_plus_numbered" and any(QUOTE not in task["shared_context"] for task in long["tasks"]):
                raise ValueError("A classified task lost its shared source")
            elif name == "chinese_list" and long["tasks"][1]["dependencies"] != ["subtask-1"]:
                raise ValueError("Chinese numbering lost a dependency")
            elif name == "explicit_dependencies" and long["tasks"][2]["dependencies"] != ["subtask-1", "subtask-2"]:
                raise ValueError("The resolved task must wait for both predecessors")
            elif name == "headed_bullets" and (long["decision_source"] != "headed_bullet_structure"
                                               or long["tasks"][1]["dependencies"] != ["subtask-1"]):
                raise ValueError("Declared bullet list lost its structure or dependency")
            results[name] = {"path": "long" if long else "short", "status": long["status"] if long else "classified",
                             "reason": reason, "tasks": count}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=Path("checkpoints/run-3"), type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    report = {
        "scope": "real run-3 checkpoint and in-process HTTP client with experimental long path; no routing accuracy or blind measurements",
        "device": args.device, "precision": "fp32", "prior_parser_git_revision": BASELINE_REVISION,
        "parser_sha256": hashlib.sha256(Path("src/enterprise_router/long_task.py").read_bytes()).hexdigest(),
        "frozen_train_validation_compatibility": compare_plans(args.model),
        "scenarios": smoke(args.model, args.device),
    }
    with (args.model / "model.safetensors").open("rb") as model:
        report["checkpoint_sha256"] = hashlib.file_digest(model, "sha256").hexdigest()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
